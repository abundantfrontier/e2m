# Round 9 failure analysis

Search: {'jobs': 300, 'tried': 687464, 'near_miss_heldout': 108, 'v3_rejects': 41014}. Model stage: {'jobs': 694, 'heldout_jobs': 382, 'claimed_wins': 30}.

Claims removed by the audit:

- search-r8 heldout he82_prime_length size: recheck_ok=True holdout_ok=True holdout9_ok=False mismatch: ref ret=0 cand ret=512 status=ok {"args": [{"id": "s", "ptr": "cstr", "data": "lA Cy81eduum9iAZngr.5Yq1qf13A6ar2wC.5gZx8.si9grq.4wxow9YZCu784jxu22g.Bv1fpgwCYlfvk5zmd.tomq53m6nkdpnXB9zyY,qaeX0 .XwbXAx6gm4cv749ktryB5tp42Ak.7daxjm0Zpx5gx596,iwA1As.7 o5c3p70dCxs.afxarj,fC2to1wmmYqA5l2i frx18q0.Aievvxaqg8djjfBka03ztZ1C2mb4ytnizx16skh9in

Round-8 search wins v3.1 rejects:

- he114_min_subarray_sum:size mismatch: ref ret=-2 cand ret=-9223372036854775808 cand status=ok
- mbpp256_count_primes:size mismatch: ref ret=550 cand ret=None cand status=insn_limit

Speed wins whose llvm-mca estimate is not better on both CPUs:

- model val exebench_decodeChar_3cfd1b5dd631: {"znver3": {"cand": 107, "bar": 107}, "skylake": {"cand": 160, "bar": 160}}
- model heldout he121_sum_odd_even_idx: {"znver3": {"cand": 296, "bar": 296}, "skylake": {"cand": 413, "bar": 413}}
- model val exebench_bitscanforward_fb74b402bbd6: {"znver3": {"cand": 308, "bar": 258}, "skylake": {"cand": 311, "bar": 310}}
- search val exebench_bitscanforward_fb74b402bbd6: {"znver3": {"cand": 308, "bar": 258}, "skylake": {"cand": 310, "bar": 310}}
- model val exebench_checkBid_1220af5db7f5: {"znver3": {"cand": 207, "bar": 304}, "skylake": {"cand": 260, "bar": 211}}
- model val exebench_fls_49f6119f1d94: {"znver3": {"cand": 405, "bar": 207}, "skylake": {"cand": 185, "bar": 310}}
- search val exebench_fls_49f6119f1d94: {"znver3": {"cand": 405, "bar": 207}, "skylake": {"cand": 161, "bar": 310}}
- model val exebench_compareInt_a01eca854fb2: {"znver3": {"cand": 260, "bar": 230}, "skylake": {"cand": 318, "bar": 210}}
- model val exebench_ffi_test_10_a30a09c59164: {"znver3": {"cand": 2110, "bar": 2202}, "skylake": {"cand": 3513, "bar": 3009}}
- search-r8 val exebench_foo_23303579f55d: {"znver3": {"cand": 248, "bar": 207}, "skylake": {"cand": 388, "bar": 286}}
- search-r8 heldout mbpp100_next_palindrome: {"znver3": {"cand": 1754, "bar": 577}, "skylake": {"cand": 5302, "bar": 762}}
