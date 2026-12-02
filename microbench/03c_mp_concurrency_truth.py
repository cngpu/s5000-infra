import torch, torch_musa, triton, triton.language as tl

@triton.jit
def spin_kernel(x_ptr, y_ptr, n_elements, iters: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    val = tl.load(x_ptr + offs, mask=mask)
    for _ in range(iters):
        val = val * 1.00001 + 0.00001
    tl.store(y_ptr + offs, val, mask=mask)

def test_pair(n_blk_1, n_blk_2, prio1=0, prio2=0):
    s1 = torch.musa.Stream(priority=prio1)
    s2 = torch.musa.Stream(priority=prio2)
    x1 = torch.ones(n_blk_1 * 256, dtype=torch.float32, device="musa:0")
    y1 = torch.empty_like(x1)
    x2 = torch.ones(n_blk_2 * 256, dtype=torch.float32, device="musa:0")
    y2 = torch.empty_like(x2)
    fn1 = lambda: spin_kernel[(n_blk_1,)](x1, y1, x1.numel(), iters=20000, BLOCK=256)
    fn2 = lambda: spin_kernel[(n_blk_2,)](x2, y2, x2.numel(), iters=20000, BLOCK=256)
    for _ in range(3): fn1(); fn2()
    torch.musa.synchronize()

    e0, e1 = torch.musa.Event(enable_timing=True), torch.musa.Event(enable_timing=True)
    e0.record()
    for _ in range(10): fn1()
    e1.record(); torch.musa.synchronize(); t1 = e0.elapsed_time(e1)/10
    e0.record()
    for _ in range(10): fn2()
    e1.record(); torch.musa.synchronize(); t2 = e0.elapsed_time(e1)/10

    ev0, ev1, ev2 = torch.musa.Event(), torch.musa.Event(), torch.musa.Event()
    e0.record()
    for _ in range(10):
        cur = torch.musa.current_stream()
        ev0.record(cur)
        s1.wait_event(ev0); s2.wait_event(ev0)
        with torch.musa.stream(s1): fn1(); ev1.record(s1)
        with torch.musa.stream(s2): fn2(); ev2.record(s2)
        cur.wait_event(ev1); cur.wait_event(ev2)
    e1.record(); torch.musa.synchronize()
    t_ov = e0.elapsed_time(e1)/10
    t_seq = t1 + t2
    eff = (t_seq - t_ov) / min(t1, t2) * 100
    print(f"Blocks ({n_blk_1:2d}+{n_blk_2:2d})/56 [prio={prio1},{prio2}]: t1={t1:.3f}ms, t2={t2:.3f}ms, seq={t_seq:.3f}ms | ov={t_ov:.3f}ms | speedup={t_seq/t_ov:.2f}x | eff={eff:.1f}%")

if __name__ == "__main__":
    print("=== S5000 (56 MPs) Hardware Concurrent Compute Kernel Test ===")
    test_pair(8, 8)
    test_pair(16, 16)
    test_pair(28, 28)
    test_pair(40, 16)
    test_pair(56, 16)
    test_pair(28, 28, prio1=-1, prio2=0)
