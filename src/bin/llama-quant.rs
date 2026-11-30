//! Std-only CLI port of llama.cpp's quantize tool.
//!
//! Reads a GGUF model with tensor data, converts every tensor to one of the
//! types implemented by `NativeQuantizer`, and writes a new GGUF with
//! `model_saver::save_model`. Metadata is copied where `SavedValue` supports it.

use std::env;
use std::fs;

use llama_cpp_rust::arch::arch_from_string;
use llama_cpp_rust::gguf::{
    gguf_get_arr_n, gguf_get_arr_str, gguf_get_val_bool, gguf_get_val_f32, gguf_get_val_i32,
    gguf_get_val_i64, gguf_get_val_str, gguf_get_val_u32, gguf_get_val_u64, gguf_init_from_file,
    GgufContext, GgufInitParams, GgufType, GgmlContext, GgmlType,
};
use llama_cpp_rust::model_saver::{save_model, SavedTensor, SavedValue};
use llama_cpp_rust::quant::{
    dequantize_slab, q4_k_m_tensor_type, quantize_slab, tensor_allows_quantization, FType,
    NativeQuantizer, QTensor, QType, QuantizeParams,
};

const USAGE: &str = "\
Usage: llama-quant --input <model.gguf> --output <out.gguf> -q <type>

Options:
  --input <path>    Input GGUF model
  --output <path>   Output GGUF model
  -q, --type <type> Target type (q4_k_m selects a per-tensor mixture)
  --help            Print this help";

const SUPPORTED: &[(&str, QType)] = &[
    ("f32", QType::F32),
    ("f16", QType::F16),
    ("bf16", QType::Bf16),
    ("q4_0", QType::Q4_0),
    ("q4_1", QType::Q4_1),
    ("q5_0", QType::Q5_0),
    ("q5_1", QType::Q5_1),
    ("q8_0", QType::Q8_0),
    ("q4_k", QType::Q4K),
    ("q5_k", QType::Q5K),
    ("q6_k", QType::Q6K),
];

#[derive(Clone, Copy)]
enum Target {
    Single(QType),
    Q4KMixed,
}

fn supported_names() -> String {
    SUPPORTED
        .iter()
        .map(|(name, _)| *name)
        .chain(std::iter::once("q4_k_m"))
        .collect::<Vec<_>>()
        .join(", ")
}

fn parse_type(name: &str) -> std::result::Result<Target, String> {
    let lower = name.to_ascii_lowercase();
    if lower == "q4_k_m" {
        return Ok(Target::Q4KMixed);
    }
    for (candidate, ty) in SUPPORTED {
        if *candidate == lower {
            return Ok(Target::Single(*ty));
        }
    }
    Err(format!(
        "unsupported type '{name}'; supported types: {}",
        supported_names()
    ))
}

fn ftype_for(ty: QType) -> FType {
    match ty {
        QType::Q4K => FType::MostlyQ4KM,
        QType::Q5K => FType::MostlyQ5KM,
        QType::Q6K => FType::MostlyQ6K,
        QType::F32 => FType::AllF32,
        QType::F16 => FType::MostlyF16,
        QType::Bf16 => FType::MostlyBf16,
        QType::Q4_0 => FType::MostlyQ4_0,
        QType::Q4_1 => FType::MostlyQ4_1,
        QType::Q5_0 => FType::MostlyQ5_0,
        QType::Q5_1 => FType::MostlyQ5_1,
        QType::Q8_0 => FType::MostlyQ8_0,
        _ => FType::AllF32,
    }
}

fn decode_array_f32(data: &[u8]) -> Vec<f32> {
    data.chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}

fn decode_array_i32(data: &[u8]) -> Vec<i32> {
    data.chunks_exact(4)
        .map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}

fn kv_id(ctx: &GgufContext, key: &str) -> Option<i64> {
    ctx.kv
        .iter()
        .position(|k| k.key == key)
        .map(|i| i as i64)
}

fn kv_u32(ctx: &GgufContext, key: &str) -> u32 {
    kv_id(ctx, key)
        .map(|id| gguf_get_val_u32(ctx, id))
        .unwrap_or(0)
}

fn kv_str(ctx: &GgufContext, key: &str) -> String {
    kv_id(ctx, key)
        .map(|id| gguf_get_val_str(ctx, id).to_owned())
        .unwrap_or_default()
}

/// Choose the tensor type for one tensor; `q4_k_m` follows the mixed K-quant rules.
fn target_for_tensor(
    target: Target,
    name: &str,
    ne: [i64; 4],
    src_ty: QType,
    arch: llama_cpp_rust::arch::Arch,
    params: &QuantizeParams,
    n_unused_from: i32,
    n_layer: i32,
) -> QType {
    match target {
        Target::Single(ty) => ty,
        Target::Q4KMixed => {
            let tensor = QTensor {
                name: name.to_owned(),
                ne,
                ty: src_ty,
                data: Vec::new(),
                split: 0,
                offset: 0,
            };
            if !tensor_allows_quantization(params, arch, &tensor) {
                return src_ty;
            }
            q4_k_m_tensor_type(name, ne[0], n_unused_from, n_layer)
        }
    }
}

/// Copy every metadata value `SavedValue` can represent. The file type and
/// quantization version are refreshed below instead of copied verbatim.
fn copy_metadata(ctx: &GgufContext, ftype: FType) -> Vec<(String, SavedValue)> {
    let mut out = Vec::with_capacity(ctx.kv.len() + 2);
    for (i, kv) in ctx.kv.iter().enumerate() {
        let id = i as i64;
        if kv.key == "general.file_type" || kv.key == "general.quantization_version" {
            continue;
        }
        let value = if kv.is_array {
            let n = gguf_get_arr_n(ctx, id);
            match kv.type_ {
                GgufType::String => Some(SavedValue::StringArray(
                    (0..n)
                        .map(|j| gguf_get_arr_str(ctx, id, j).to_owned())
                        .collect(),
                )),
                GgufType::Int32 => {
                    Some(SavedValue::I32Array(decode_array_i32(&kv.data)))
                }
                GgufType::Float32 => {
                    Some(SavedValue::F32Array(decode_array_f32(&kv.data)))
                }
                _ => {
                    eprintln!(
                        "warning: skipping array metadata '{}' of type {:?}",
                        kv.key, kv.type_
                    );
                    None
                }
            }
        } else {
            match kv.type_ {
                GgufType::Bool => Some(SavedValue::Bool(gguf_get_val_bool(ctx, id))),
                GgufType::Uint32 => Some(SavedValue::U32(gguf_get_val_u32(ctx, id))),
                GgufType::Int32 => Some(SavedValue::I32(gguf_get_val_i32(ctx, id))),
                GgufType::Uint64 => Some(SavedValue::U64(gguf_get_val_u64(ctx, id))),
                GgufType::Int64 => Some(SavedValue::I64(gguf_get_val_i64(ctx, id))),
                GgufType::Float32 => Some(SavedValue::F32(gguf_get_val_f32(ctx, id))),
                GgufType::String => {
                    Some(SavedValue::String(gguf_get_val_str(ctx, id).to_owned()))
                }
                _ => {
                    eprintln!(
                        "warning: skipping metadata '{}' of type {:?}",
                        kv.key, kv.type_
                    );
                    None
                }
            }
        };
        if let Some(value) = value {
            out.push((kv.key.clone(), value));
        }
    }
    out.push((
        "general.file_type".to_owned(),
        SavedValue::U32(ftype.as_i32() as u32),
    ));
    out.push((
        "general.quantization_version".to_owned(),
        SavedValue::U32(2),
    ));
    out
}

fn to_f32(src_ty: QType, src: &[u8], n_per_row: usize, nrows: i64) -> std::result::Result<Vec<f32>, String> {
    let need = nrows as usize * n_per_row;
    if src_ty == QType::F32 {
        if src.len() < need * 4 {
            return Err(format!(
                "f32 tensor data is {} bytes, expected {}",
                src.len(),
                need * 4
            ));
        }
        return Ok(src
            .chunks_exact(4)
            .take(need)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect());
    }
    let quant = NativeQuantizer;
    let mut out = vec![0.0f32; need];
    dequantize_slab(&quant, src_ty, src, &mut out, 1)
        .map_err(|e| format!("cannot dequantize from {} ({e}); supported types: {}", src_ty.name(), supported_names()))?;
    Ok(out)
}

fn convert_tensor(
    name: &str,
    ne: [i64; 4],
    src_ty: QType,
    src: &[u8],
    requested: QType,
) -> std::result::Result<SavedTensor, String> {
    let mut target = requested;
    if target.blck_size() > 1 && ne[0] % target.blck_size() != 0 {
        eprintln!(
            "warning: tensor '{name}' has {} columns, not divisible by {}; using f16",
            ne[0],
            target.blck_size()
        );
        target = QType::F16;
    }
    let out_ty = GgmlType::try_from(target as i32)
        .map_err(|e| format!("cannot convert tensor '{name}': {e}"))?;
    let out_data = if src_ty == target {
        src.to_vec()
    } else {
        let n_per_row = ne[0].max(0) as usize;
        let nrows = (ne[1].max(0) as i64) * ne[2].max(0) * ne[3].max(0);
        let row_size = target.row_size(ne[0]);
        if row_size == 0 {
            return Err(format!("invalid target row size for tensor '{name}'"));
        }
        let slab = to_f32(src_ty, src, n_per_row, nrows)
            .map_err(|e| format!("tensor '{name}': {e}"))?;
        let quant = NativeQuantizer;
        let mut work = vec![0u8; nrows.max(0) as usize * row_size];
        let written = quantize_slab(
            &quant,
            target,
            &slab,
            &mut work,
            0,
            nrows,
            ne[1].max(1),
            n_per_row,
            None,
        )
        .map_err(|e| format!("tensor '{name}': {e}"))?;
        work.truncate(written);
        work
    };
    let ne_usize: Vec<usize> = ne
        .iter()
        .map(|&d| usize::try_from(d).unwrap_or(0))
        .collect();
    Ok(SavedTensor {
        name: name.to_owned(),
        shape: ne_usize,
        ty: out_ty,
        data: out_data,
    })
}

fn value(
    args: &mut impl Iterator<Item = String>,
    flag: &str,
) -> std::result::Result<String, String> {
    args.next()
        .ok_or_else(|| format!("missing value for {flag}"))
}

fn run() -> std::result::Result<(), String> {
    let mut input: Option<String> = None;
    let mut output: Option<String> = None;
    let mut type_name: Option<String> = None;
    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--help" | "-h" => {
                println!("{USAGE}\nSupported types: {}", supported_names());
                return Ok(());
            }
            "--input" => input = Some(value(&mut args, "--input")?),
            "--output" => output = Some(value(&mut args, "--output")?),
            "-q" | "--type" => type_name = Some(value(&mut args, arg.as_str())?),
            other => return Err(format!("unknown argument: {other}\n{USAGE}")),
        }
    }
    let input = input.ok_or_else(|| format!("missing --input\n{USAGE}"))?;
    let output = output.ok_or_else(|| format!("missing --output\n{USAGE}"))?;
    let type_name = type_name.ok_or_else(|| format!("missing --type\n{USAGE}"))?;
    let target = parse_type(&type_name)?;
    let ftype = match target {
        Target::Single(ty) => ftype_for(ty),
        Target::Q4KMixed => FType::MostlyQ4KM,
    };

    let input_size = fs::metadata(&input)
        .map_err(|e| format!("failed to stat '{input}': {e}"))?
        .len();
    let mut params = GgufInitParams {
        no_alloc: false,
        ctx: Some(GgmlContext::default()),
    };
    let ctx = gguf_init_from_file(&input, &mut params)
        .map_err(|e| format!("failed to read '{input}': {e}"))?;
    let tensors_src = params
        .ctx
        .ok_or_else(|| String::from("gguf_init_from_file did not allocate tensor data"))?
        .tensors;
    if tensors_src.len() != ctx.info.len() {
        return Err(String::from("tensor count mismatch in gguf_init_from_file"));
    }

    let metadata = copy_metadata(&ctx, ftype);
    let arch_name = kv_str(&ctx, "general.architecture");
    let arch = arch_from_string(&arch_name);
    let n_block = kv_u32(&ctx, "block_count") as i32;
    let n_shared = kv_u32(&ctx, &format!("{arch_name}.attention.shared_kv_layers")) as i32;
    let n_unused_from = if n_shared > 0 && n_shared <= n_block {
        n_block - n_shared
    } else {
        -1
    };
    let params = QuantizeParams::default();
    let mut tensors = Vec::with_capacity(ctx.info.len());
    for (info, src) in ctx.info.iter().zip(tensors_src.iter()) {
        let src_ty = QType::from_i32(info.t.type_ as i32)
            .ok_or_else(|| format!("unsupported input tensor type for '{}'", info.t.name))?;
        let tensor_ty = target_for_tensor(
            target,
            &info.t.name,
            info.t.ne,
            src_ty,
            arch,
            &params,
            n_unused_from,
            n_block,
        );
        tensors.push(convert_tensor(
            &info.t.name,
            info.t.ne,
            src_ty,
            &src.data,
            tensor_ty,
        )?);
    }
    save_model(&output, &tensors, &metadata)
        .map_err(|e| format!("failed to write '{output}': {e}"))?;
    let output_size = fs::metadata(&output)
        .map_err(|e| format!("failed to stat '{output}': {e}"))?
        .len();
    let type_label = match target {
        Target::Single(ty) => ty.name(),
        Target::Q4KMixed => "q4_k_m",
    };
    println!(
        "input={input_size} bytes output={output_size} bytes tensors={} type={}",
        tensors.len(),
        type_label
    );
    Ok(())
}

fn main() {
    if let Err(err) = run() {
        eprintln!("error: {err}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q4_k_m_targets_fused_qkv_with_q5_k() {
        let params = QuantizeParams::default();
        let arch = arch_from_string("llama");
        let ty = target_for_tensor(
            Target::Q4KMixed,
            "blk.0.attn_qkv.weight",
            [4096, 4096, 1, 1],
            QType::F16,
            arch,
            &params,
            -1,
            32,
        );
        assert_eq!(ty, QType::Q5K);
    }

    #[test]
    fn q4_k_m_targets_respect_unused_kv_and_shape() {
        let params = QuantizeParams::default();
        let arch = arch_from_string("llama");
        let unused = target_for_tensor(
            Target::Q4KMixed,
            "blk.10.attn_v.weight",
            [4096, 4096, 1, 1],
            QType::F16,
            arch,
            &params,
            8,
            32,
        );
        assert_eq!(unused, QType::Q4_0);
        let odd = target_for_tensor(
            Target::Q4KMixed,
            "blk.0.ffn_up.weight",
            [300, 4096, 1, 1],
            QType::F16,
            arch,
            &params,
            -1,
            32,
        );
        assert_eq!(odd, QType::F16);
    }
}
