//! FFI to the device-side sampling kernel in `cuda/lcr_kernels.cu`.
//!
//! All pointers passed to `sample_device` are CUDA device pointers. The kernel
//! is launched on the context stream and does not synchronize; call
//! `lcr_gpu_sync` (or await the rest of the token's GPU work) before reading
//! `out` on the host.

use crate::core::{Error, Result};
use std::ffi::{c_int, c_void};

unsafe extern "C" {
    fn lcr_gpu_sample(
        ctx: *mut c_void,
        logits: *const f32,
        n: c_int,
        temp: f32,
        top_p: f32,
        seed: u32,
        out: *mut c_int,
    ) -> c_int;
}

/// Queue sampling on the context stream. `top_p < 1` is rejected by the kernel.
pub fn sample_device(
    ctx: *mut std::ffi::c_void,
    logits: *const f32,
    n: i32,
    temp: f32,
    top_p: f32,
    seed: u32,
    out: *mut i32,
) -> Result<()> {
    let rc = unsafe { lcr_gpu_sample(ctx, logits, n, temp, top_p, seed, out) };
    if rc == 0 {
        Ok(())
    } else {
        Err(Error::new(format!("lcr_gpu_sample failed with code {rc}")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    type SampleFn = unsafe extern "C" fn(
        *mut c_void,
        *const f32,
        c_int,
        f32,
        f32,
        u32,
        *mut c_int,
    ) -> c_int;

    extern "C" fn stub(
        _ctx: *mut c_void,
        _logits: *const f32,
        _n: c_int,
        _temp: f32,
        _top_p: f32,
        _seed: u32,
        _out: *mut c_int,
    ) -> c_int {
        0
    }

    #[test]
    fn ffi_signature_compiles() {
        let _f: SampleFn = stub;
    }
}
