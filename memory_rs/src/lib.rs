//! Dependency-free fused fixed-window memory read (spec 02).
//!
//! The Python reference in `models/memory.py` remains canonical. This crate
//! exposes a C ABI over raw `f32` CPU pointers for the clean path:
//!
//! - one query per dot over a shared or per-dot key/value row stream;
//! - relative-distance keys enter as a per-slot score bias;
//! - causal sliding window masking, softmax and the value contraction are
//!   fused in one pass over compact source rows, with no `[B,T,w,D]` or
//!   `[B,T,w,N,D]` window materialization.

/// Compute the forward read.
///
/// k:       [B,T,N,Dq] if `per_dot_k` else [B,T,Dq]
/// v:       [B,T,N,Dv] if `per_dot_v` else [B,T,Dv]
/// q:       [N,Dq]
/// rel:     [span,Dq] distance embedding (index 0 = self, increasing back)
/// out_ctx: [B,T,N,Dv]
/// out_attn:[B,T,N,span] (saved for backward; invalid slots are zero)
///
/// Returns 0 on success and -1 on invalid arguments.
#[no_mangle]
pub unsafe extern "C" fn window_read_fwd(
    k: *const f32,
    v: *const f32,
    q: *const f32,
    rel: *const f32,
    out_ctx: *mut f32,
    out_attn: *mut f32,
    b: usize,
    t: usize,
    n: usize,
    span: usize,
    d_q: usize,
    d_v: usize,
    per_dot_k: i32,
    per_dot_v: i32,
) -> i32 {
    if k.is_null()
        || v.is_null()
        || q.is_null()
        || rel.is_null()
        || out_ctx.is_null()
        || out_attn.is_null()
        || b == 0
        || t == 0
        || n == 0
        || span == 0
        || d_q == 0
        || d_v == 0
        || (per_dot_k != 0 && per_dot_k != 1)
        || (per_dot_v != 0 && per_dot_v != 1)
    {
        return -1;
    }
    let pk = per_dot_k == 1;
    let pv = per_dot_v == 1;
    let k = unsafe { std::slice::from_raw_parts(k, b * t * d_q * if pk { n } else { 1 }) };
    let v = unsafe { std::slice::from_raw_parts(v, b * t * d_v * if pv { n } else { 1 }) };
    let q = unsafe { std::slice::from_raw_parts(q, n * d_q) };
    let rel = unsafe { std::slice::from_raw_parts(rel, span * d_q) };
    let ctx = unsafe {
        std::slice::from_raw_parts_mut(out_ctx, b * t * n * d_v)
    };
    let attn = unsafe {
        std::slice::from_raw_parts_mut(out_attn, b * t * n * span)
    };

    let inv_sqrt = 1.0f32 / (d_q as f32).sqrt();
    let mut scores = vec![0.0f32; span];

    for bi in 0..b {
        for ti in 0..t {
            let first = if ti + 1 >= span { 0 } else { span - 1 - ti };
            for ni in 0..n {
                let q_off = ni * d_q;
                let mut maxv = f32::NEG_INFINITY;
                for i in first..span {
                    let idx = ti + i + 1 - span;
                    let k_off = if pk {
                        ((bi * t + idx) * n + ni) * d_q
                    } else {
                        (bi * t + idx) * d_q
                    };
                    let rel_off = (span - 1 - i) * d_q;
                    let mut z = 0.0f32;
                    for j in 0..d_q {
                        z += (k[k_off + j] + rel[rel_off + j]) * q[q_off + j];
                    }
                    let s = z * inv_sqrt;
                    scores[i] = s;
                    if s > maxv {
                        maxv = s;
                    }
                }
                let mut sum = 0.0f32;
                for i in first..span {
                    let e = (scores[i] - maxv).exp();
                    scores[i] = e;
                    sum += e;
                }
                let inv_sum = 1.0f32 / sum;
                let attn_off = ((bi * t + ti) * n + ni) * span;
                for item in &mut attn[attn_off..attn_off + span] {
                    *item = 0.0;
                }
                for i in first..span {
                    attn[attn_off + i] = scores[i] * inv_sum;
                }
                let ctx_off = ((bi * t + ti) * n + ni) * d_v;
                for item in &mut ctx[ctx_off..ctx_off + d_v] {
                    *item = 0.0;
                }
                for i in first..span {
                    let a = attn[attn_off + i];
                    let idx = ti + i + 1 - span;
                    let v_off = if pv {
                        ((bi * t + idx) * n + ni) * d_v
                    } else {
                        (bi * t + idx) * d_v
                    };
                    for d in 0..d_v {
                        ctx[ctx_off + d] += a * v[v_off + d];
                    }
                }
            }
        }
    }
    0
}

/// Compute gradients for `window_read_fwd` and zero all output buffers.
///
/// gk has the shape of k, gv the shape of v, gq [N,Dq], grel [span,Dq].
/// Returns 0 on success and -1 on invalid arguments.
#[no_mangle]
pub unsafe extern "C" fn window_read_bwd(
    k: *const f32,
    v: *const f32,
    q: *const f32,
    rel: *const f32,
    attn: *const f32,
    g_ctx: *const f32,
    gk: *mut f32,
    gv: *mut f32,
    gq: *mut f32,
    grel: *mut f32,
    b: usize,
    t: usize,
    n: usize,
    span: usize,
    d_q: usize,
    d_v: usize,
    per_dot_k: i32,
    per_dot_v: i32,
) -> i32 {
    if k.is_null()
        || v.is_null()
        || q.is_null()
        || rel.is_null()
        || attn.is_null()
        || g_ctx.is_null()
        || gk.is_null()
        || gv.is_null()
        || gq.is_null()
        || grel.is_null()
        || b == 0
        || t == 0
        || n == 0
        || span == 0
        || d_q == 0
        || d_v == 0
        || (per_dot_k != 0 && per_dot_k != 1)
        || (per_dot_v != 0 && per_dot_v != 1)
    {
        return -1;
    }
    let pk = per_dot_k == 1;
    let pv = per_dot_v == 1;
    let k = unsafe { std::slice::from_raw_parts(k, b * t * d_q * if pk { n } else { 1 }) };
    let v = unsafe { std::slice::from_raw_parts(v, b * t * d_v * if pv { n } else { 1 }) };
    let q = unsafe { std::slice::from_raw_parts(q, n * d_q) };
    let rel = unsafe { std::slice::from_raw_parts(rel, span * d_q) };
    let attn = unsafe { std::slice::from_raw_parts(attn, b * t * n * span) };
    let g_ctx = unsafe { std::slice::from_raw_parts(g_ctx, b * t * n * d_v) };
    let gk = unsafe {
        std::slice::from_raw_parts_mut(gk, b * t * d_q * if pk { n } else { 1 })
    };
    let gv = unsafe {
        std::slice::from_raw_parts_mut(gv, b * t * d_v * if pv { n } else { 1 })
    };
    let gq = unsafe { std::slice::from_raw_parts_mut(gq, n * d_q) };
    let grel = unsafe { std::slice::from_raw_parts_mut(grel, span * d_q) };

    gk.fill(0.0);
    gv.fill(0.0);
    gq.fill(0.0);
    grel.fill(0.0);

    let inv_sqrt = 1.0f32 / (d_q as f32).sqrt();
    let mut da = vec![0.0f32; span];

    for bi in 0..b {
        for ti in 0..t {
            let first = if ti + 1 >= span { 0 } else { span - 1 - ti };
            for ni in 0..n {
                let q_off = ni * d_q;
                let attn_off = ((bi * t + ti) * n + ni) * span;
                let gctx_off = ((bi * t + ti) * n + ni) * d_v;
                let mut avg = 0.0f32;
                for i in first..span {
                    let a = attn[attn_off + i];
                    let idx = ti + i + 1 - span;
                    let v_off = if pv {
                        ((bi * t + idx) * n + ni) * d_v
                    } else {
                        (bi * t + idx) * d_v
                    };
                    let mut dot = 0.0f32;
                    for d in 0..d_v {
                        dot += g_ctx[gctx_off + d] * v[v_off + d];
                    }
                    da[i] = dot;
                    avg += a * dot;
                    for d in 0..d_v {
                        gv[v_off + d] += a * g_ctx[gctx_off + d];
                    }
                }
                for i in first..span {
                    let a = attn[attn_off + i];
                    let dz = inv_sqrt * a * (da[i] - avg);
                    let idx = ti + i + 1 - span;
                    let k_off = if pk {
                        ((bi * t + idx) * n + ni) * d_q
                    } else {
                        (bi * t + idx) * d_q
                    };
                    let rel_off = (span - 1 - i) * d_q;
                    for j in 0..d_q {
                        let qv = q[q_off + j];
                        let kval = k[k_off + j];
                        gq[q_off + j] += dz * (kval + rel[rel_off + j]);
                        let g = dz * qv;
                        gk[k_off + j] += g;
                        grel[rel_off + j] += g;
                    }
                }
            }
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(state: &mut u64) -> f32 {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        let bits = (*state >> 40) as u32;
        (bits as f32 / 16_777_216.0) - 0.5
    }

    #[test]
    fn forward_and_backward_are_finite_and_causal() {
        let (b, t, n, span, dq, dv) = (2usize, 5usize, 2usize, 4usize, 3usize, 3usize);
        let mut state = 7u64;
        let mut fill = |len: usize| -> Vec<f32> { (0..len).map(|_| lcg(&mut state)).collect() };
        let k = fill(b * t * n * dq);
        let v = fill(b * t * n * dv);
        let q = fill(n * dq);
        let rel = fill(span * dq);
        let mut ctx = vec![0.0; b * t * n * dv];
        let mut attn = vec![0.0; b * t * n * span];
        let rc = unsafe {
            window_read_fwd(
                k.as_ptr(), v.as_ptr(), q.as_ptr(), rel.as_ptr(),
                ctx.as_mut_ptr(), attn.as_mut_ptr(),
                b, t, n, span, dq, dv, 1, 1,
            )
        };
        assert_eq!(rc, 0);
        assert!(ctx.iter().all(|x| x.is_finite()));
        for row in 0..b * t * n {
            let sum: f32 = attn[row * span..(row + 1) * span].iter().sum();
            assert!((sum - 1.0).abs() < 1e-5);
        }
        // At t=0 only the last slot (distance 0, itself) is valid.
        for bi in 0..b {
            for ni in 0..n {
                let off = ((bi * t + 0) * n + ni) * span;
                assert_eq!(attn[off + span - 1], 1.0);
                for i in 0..span - 1 {
                    assert_eq!(attn[off + i], 0.0);
                }
            }
        }
        let g_ctx = fill(b * t * n * dv);
        let mut gk = vec![0.0; k.len()];
        let mut gv = vec![0.0; v.len()];
        let mut gq = vec![0.0; q.len()];
        let mut grel = vec![0.0; rel.len()];
        let rc = unsafe {
            window_read_bwd(
                k.as_ptr(), v.as_ptr(), q.as_ptr(), rel.as_ptr(),
                attn.as_ptr(), g_ctx.as_ptr(),
                gk.as_mut_ptr(), gv.as_mut_ptr(), gq.as_mut_ptr(), grel.as_mut_ptr(),
                b, t, n, span, dq, dv, 1, 1,
            )
        };
        assert_eq!(rc, 0);
        assert!(gk.iter().all(|x| x.is_finite()));
        assert!(gv.iter().all(|x| x.is_finite()));
        assert!(gq.iter().all(|x| x.is_finite()));
        assert!(grel.iter().all(|x| x.is_finite()));
        // The last row is only ever read by the final position's self slot:
        // its value gradient is that slot's attention weight times g_ctx.
        for bi in 0..b {
            for ni in 0..n {
                let aoff = ((bi * t + (t - 1)) * n + ni) * span + (span - 1);
                let a = attn[aoff];
                let voff = ((bi * t + (t - 1)) * n + ni) * dv;
                let goff = ((bi * t + (t - 1)) * n + ni) * dv;
                for d in 0..dv {
                    assert!((gv[voff + d] - a * g_ctx[goff + d]).abs() < 1e-6);
                }
            }
        }
    }

    fn objective(k: &[f32], v: &[f32], q: &[f32], rel: &[f32], g: &[f32],
                 b: usize, t: usize, n: usize, span: usize, dq: usize, dv: usize,
                 pk: i32, pv: i32) -> f32 {
        let mut ctx = vec![0.0; b * t * n * dv];
        let mut attn = vec![0.0; b * t * n * span];
        let rc = unsafe {
            window_read_fwd(
                k.as_ptr(), v.as_ptr(), q.as_ptr(), rel.as_ptr(),
                ctx.as_mut_ptr(), attn.as_mut_ptr(), b, t, n, span, dq, dv, pk, pv)
        };
        assert_eq!(rc, 0);
        ctx.iter().zip(g).map(|(a, b)| a * b).sum()
    }

    #[test]
    fn backward_matches_finite_differences() {
        let (b, t, n, span, dq, dv) = (1usize, 3usize, 2usize, 3usize, 2usize, 2usize);
        let mut state = 19u64;
        let mut fill = |len: usize| -> Vec<f32> { (0..len).map(|_| lcg(&mut state)).collect() };
        let k = fill(b * t * n * dq);
        let v = fill(b * t * n * dv);
        let q = fill(n * dq);
        let rel = fill(span * dq);
        let g_ctx = fill(b * t * n * dv);
        let mut ctx = vec![0.0; b * t * n * dv];
        let mut attn = vec![0.0; b * t * n * span];
        let mut gk = vec![0.0; k.len()];
        let mut gv = vec![0.0; v.len()];
        let mut gq = vec![0.0; q.len()];
        let mut grel = vec![0.0; rel.len()];
        unsafe {
            assert_eq!(window_read_fwd(
                k.as_ptr(), v.as_ptr(), q.as_ptr(), rel.as_ptr(),
                ctx.as_mut_ptr(), attn.as_mut_ptr(), b, t, n, span, dq, dv, 1, 1), 0);
            assert_eq!(window_read_bwd(
                k.as_ptr(), v.as_ptr(), q.as_ptr(), rel.as_ptr(),
                attn.as_ptr(), g_ctx.as_ptr(),
                gk.as_mut_ptr(), gv.as_mut_ptr(), gq.as_mut_ptr(), grel.as_mut_ptr(),
                b, t, n, span, dq, dv, 1, 1), 0);
        }
        let eps = 2e-2f32;
        let check = |base: &[f32], grad: &[f32], which: u8| {
            for idx in 0..base.len() {
                let mut plus = base.to_vec();
                let mut minus = base.to_vec();
                plus[idx] += eps;
                minus[idx] -= eps;
                let val = |x: &[f32]| match which {
                    0 => objective(x, &v, &q, &rel, &g_ctx, b, t, n, span, dq, dv, 1, 1),
                    1 => objective(&k, x, &q, &rel, &g_ctx, b, t, n, span, dq, dv, 1, 1),
                    2 => objective(&k, &v, x, &rel, &g_ctx, b, t, n, span, dq, dv, 1, 1),
                    _ => objective(&k, &v, &q, x, &g_ctx, b, t, n, span, dq, dv, 1, 1),
                };
                let numeric = (val(&plus) - val(&minus)) / (2.0 * eps);
                assert!((numeric - grad[idx]).abs() < 2e-2,
                        "which={which} idx={idx} numeric={numeric} analytic={}", grad[idx]);
            }
        };
        check(&k, &gk, 0);
        check(&v, &gv, 1);
        check(&q, &gq, 2);
        check(&rel, &grel, 3);
    }

    #[test]
    fn shared_rows_match_per_dot_when_slices_are_equal() {
        let (b, t, n, span, dq, dv) = (1usize, 4usize, 2usize, 3usize, 2usize, 2usize);
        let mut st = 11u64;
        let mut fill = |len: usize| -> Vec<f32> { (0..len).map(|_| lcg(&mut st)).collect() };
        let k1 = fill(b * t * dq);
        let v1 = fill(b * t * dv);
        let q = fill(n * dq);
        let rel = fill(span * dq);
        // Per-dot k/v with identical slices for both dots.
        let mut kp = vec![0.0; b * t * n * dq];
        let mut vp = vec![0.0; b * t * n * dv];
        for bt in 0..b * t {
            for ni in 0..n {
                for j in 0..dq {
                    kp[(bt * n + ni) * dq + j] = k1[bt * dq + j];
                }
                for d in 0..dv {
                    vp[(bt * n + ni) * dv + d] = v1[bt * dv + d];
                }
            }
        }
        let mut c1 = vec![0.0; b * t * n * dv];
        let mut a1 = vec![0.0; b * t * n * span];
        let mut c2 = vec![0.0; b * t * n * dv];
        let mut a2 = vec![0.0; b * t * n * span];
        unsafe {
            window_read_fwd(
                k1.as_ptr(), v1.as_ptr(), q.as_ptr(), rel.as_ptr(),
                c1.as_mut_ptr(), a1.as_mut_ptr(), b, t, n, span, dq, dv, 0, 0,
            );
            window_read_fwd(
                kp.as_ptr(), vp.as_ptr(), q.as_ptr(), rel.as_ptr(),
                c2.as_mut_ptr(), a2.as_mut_ptr(), b, t, n, span, dq, dv, 1, 1,
            );
        }
        for i in 0..c1.len() {
            assert!((c1[i] - c2[i]).abs() < 1e-6);
        }
        for i in 0..a1.len() {
            assert!((a1[i] - a2[i]).abs() < 1e-6);
        }
    }
}
