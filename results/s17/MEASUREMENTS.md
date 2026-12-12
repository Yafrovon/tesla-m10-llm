# WRX80 Q8 measurements

Every ordinary run starts a fresh engine. Short decode is the harmonic mean of Python, TypeScript and 8K SQL generated tokens/s. Long decode measures the SQL answer after reading the indicated context. Continuation measures the separate extended output. A blank means that workload was outside the run tier. A load failure stays in the record.

| Run ID | Short decode | 8K checks / 10 | Long tokens | Read seconds | Long decode | Long checks / 10 | Continuation | Follow-up | Tool read / answer |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 20261211-184656-s17-stock-full-a | 171.55 | 10 | 63453 | 8.4 | 211.5 | 10 | 172.3 | 0 | True / True |
| 20261211-184837-s17-one-full-a |  |  |  |  |  |  |  |  |  |
| Load or test error | engine/server exited during load: [server] legend   pp=prompt read  tg=generation  c=cached  acc=drafts accepted  dl=tokens per window  hit=expert cache  pcie=routed experts over PCIe | | | | | | | | |
| 20261211-184950-s17-one-full-fix | 190.26 | 10 | 63453 | 8.5 | 210.4 | 10 | 152.0 | 0 | True / True |
| 20261211-185128-s17-two-full-a | 183.25 | 10 | 63453 | 8.5 | 196.9 | 10 | 147.8 | 0 | True / True |
| 20261211-185308-s17-suffix-full-a | 175.47 | 10 | 63453 | 8.5 | 201.6 | 10 | 150.1 | 0 | True / True |
| 20261211-185447-s17-combined-full-a | 184.01 | 10 | 63453 | 8.5 | 208.3 | 10 | 154.0 | 0

The reconciliation rule says to use the highest seq for each (hub, parcel) *before* filtering by state. The highest seq is 2, | True / True |
| 20261211-185627-s17-stock-full-b | 174.74 | 10 | 63453 | 8.5 | 211.5 | 10 | 157.2 | 0 | True / True |
| 20261211-185807-s17-combined-screen-b | 179.89 | 10 |  |  |  |  |  |  |  |
| 20261211-185901-s17-suffix-screen-b | 173.78 | 10 |  |  |  |  |  |  |  |
| 20261211-185956-s17-two-screen-b | 180.88 | 10 |  |  |  |  |  |  |  |
| 20261211-190050-s17-one-screen-b | 183.77 | 10 |  |  |  |  |  |  |  |
| 20261211-190144-s17-stock-screen-c | 175.11 | 10 |  |  |  |  |  |  |  |
| 20261211-190240-s17-price2-full-a | 172.62 | 10 | 63453 | 8.5 | 210.6 | 10 | 170.8 | 0 | True / True |
| 20261211-190419-s17-price4-full-a | 165.89 | 10 | 63453 | 8.5 | 206.0 | 10 | 159.6 | 0 | True / True |
| 20261211-190559-s17-bounded-full-a | 149.4 | 10 | 63453 | 8.5 | 193.5 | 10 | 177.2 | 0 | True / True |
| 20261211-190739-s17-price1-screen-a | 173.51 | 10 |  |  |  |  |  |  |  |
| 20261211-190837-s17-bounded-screen-b | 151.81 | 10 |  |  |  |  |  |  |  |
| 20261211-190932-s17-price4-screen-b | 169.46 | 10 |  |  |  |  |  |  |  |
| 20261211-191028-s17-price2-screen-b | 175.22 | 10 |  |  |  |  |  |  |  |
| 20261211-191123-s17-stock-full-d | 174.58 | 10 | 63453 | 8.5 | 212.3 | 10 | 155.1 | 0 | True / False |
| 20261211-191304-s17-stock-xl-a | 173.24 | 10 | 200219 | 28.1 | 169.7 | 10 | 173.5 | 0 | True / True |
| 20261211-191434-s17-one-xl-a | 188.31 | 10 | 200219 | 28.2 | 175.0 | 10 | 152.7 | 0 | True / True |
| 20261211-191605-s17-two-xl-a | 182.54 | 10 | 200219 | 28.2 | 167.8 | 10 | 137.7 | 0 | True / True |
| 20261211-191736-s17-win512-xl-a | 178.42 | 10 | 200219 | 28.2 | 156.6 | 10 | 137.2 | 0 | True / True |
| 20261211-191911-s17-win128-xl-a | 179.39 | 10 | 200219 | 28.2 | 153.6 | 10 | 119.9 | 0 | True / True |
| 20261211-192045-s17-stock-xl-b | 176.4 | 10 | 200219 | 28.2 | 165.5 | 10 | 160.2 | 0 | True / True |
| 20261211-192215-s17-win128-full-b | 176.26 | 10 | 63453 | 8.5 | 208.5 | 10 | 137.7 | 0 | True / False |
| 20261211-192356-s17-win512-full-b | 182.58 | 10 | 63453 | 8.5 | 198.7 | 10 | 161.0 | 0 | True / True |
| 20261211-192534-s17-stock-screen-edge | 170.12 | 10 |  |  |  |  |  |  |  |
| 20261211-192629-s17-edges-full-a | 184.45 | 10 | 63453 | 8.5 | 204.4 | 10 | 149.1 | 0 | True / True |
| 20261211-192809-s17-reject-full-a | 174.46 | 10 | 63453 | 8.5 | 211.8 | 10 | 144.2 | 0 | True / True |
| 20261211-192948-s17-reject-screen-b | 175.69 | 10 |  |  |  |  |  |  |  |
| 20261211-193042-s17-edges-screen-b | 187.56 | 10 |  |  |  |  |  |  |  |
| 20261211-193137-s17-stock-screen-end | 176.35 | 10 |  |  |  |  |  |  |  |
| 20261211-193233-s17-vocab12288-full-a | 185.69 | 10 | 63453 | 8.5 | 217.4 | 10 | 154.0 | 0 | True / True |
| 20261211-193411-s17-vocab4096-full-a | 186.52 | 10 | 63453 | 8.5 | 215.2 | 10 | 159.5 | 0 | True / True |
| 20261211-193550-s17-vocab4096-screen-b | 189.22 | 10 |  |  |  |  |  |  |  |
| 20261211-193645-s17-vocab12288-screen-b | 183.8 | 10 |  |  |  |  |  |  |  |
| 20261211-193740-s17-stock-full-vocab | 174.87 | 10 | 63453 | 8.5 | 215.6 | 10 | 173.3 | 0 | True / True |
| 20261211-193918-s17-skip2-full-a | 162.91 | 10 | 63453 | 8.5 | 173.8 | 10 | 149.4 | 0 | True / True |
| 20261211-194059-s17-skip4-full-a | 132.59 | 10 | 63453 | 8.5 | 129.2 | 10 | 123.4 | 0 | True / True |
| 20261211-194246-s17-skip4-screen-b | 130.7 | 10 |  |  |  |  |  |  |  |
| 20261211-194341-s17-skip2-screen-b | 164.78 | 10 |  |  |  |  |  |  |  |
| 20261211-194435-s17-stock-screen-skip | 175.9 | 10 |  |  |  |  |  |  |  |
| 20261211-194530-s17-k8v4-full-a | 189.88 | 10 | 63453 | 10.7 | 255.0 | 10 | 155.3 | 0 | True / True |
| 20261211-194711-s17-k8v4-xl-b | 187.94 | 10 | 200219 | 34.7 | 206.0 | 10 | 156.8 | 0 | True / True |
| 20261211-194847-s17-k8v5-full-a | 186.84 | 10 | 63453 | 10.7 | 180.5 | 10 | 142.1 | 0 | True / True |
| 20261211-195032-s17-k8v5-xl-b | 189.11 | 10 | 200219 | 35.0 | 166.1 | 10 | 154.3 | 0 | True / True |
| 20261211-195210-s17-nvfp4kv-full-a | 179.26 | 10 | 63453 | 8.1 | 225.2 | 10 | 189.0 | 0 | True / True |
| 20261211-195349-s17-nvfp4kv-xl-b | 182.9 | 10 | 200219 | 26.8 | 180.7 | 10 | 151.7 | 0 | True / True |
| 20261211-195522-s17-stock-xl-kv | 175.23 | 10 | 200219 | 28.2 | 162.1 | 10 | 156.7 | 0 | True / True |
| 20261211-195653-s17-stock-full-confirm | 173.16 | 10 | 63453 | 8.5 | 214.4 | 10 | 175.0 | 0 | True / True |
| 20261211-195832-s17-one-full-confirm | 186.57 | 10 | 63453 | 8.5 | 215.0 | 10 | 168.6 | 0 | True / True |
| 20261211-200011-s17-two-full-confirm | 181.83 | 10 | 63453 | 8.5 | 218.0 | 10 | 163.2 | 0 | True / True |
| 20261211-200150-s17-combined-full-confirm | 178.04 | 10 | 63453 | 8.5 | 203.2 | 10 | 154.9 | 0 | True / True |
| 20261211-200329-s17-edges-full-confirm | 185.64 | 10 | 63453 | 8.5 | 208.0 | 10 | 154.6 | 0 | True / True |
| 20261211-200511-s17-vocab4096-full-confirm | 183.9 | 10 | 63453 | 8.5 | 218.8 | 10 | 190.4 | 0 | True / True |
| 20261211-200652-s17-vocab12288-full-confirm | 183.62 | 10 | 63453 | 8.5 | 213.7 | 10 | 156.6 | 0 | True / True |
| 20261211-200831-s17-vocab12288-xl-confirm | 185.03 | 10 | 200219 | 28.1 | 159.8 | 10 | 136.7 | 0 | True / True |
| 20261211-201001-s17-vocab4096-xl-confirm | 183.17 | 10 | 200219 | 28.2 | 153.8 | 10 | 131.6 | 0 | True / True |
| 20261211-201132-s17-edges-xl-confirm | 187.46 | 10 | 200219 | 28.2 | 154.3 | 10 | 156.3 | 0 | True / True |
| 20261211-201302-s17-combined-xl-confirm | 182.79 | 10 | 200219 | 28.2 | 176.3 | 10 | 136.7 | 0 | True / True |
| 20261211-201433-s17-two-xl-confirm | 180.24 | 10 | 200219 | 28.2 | 155.9 | 10 | 156.7 | 0 | True / True |
| 20261211-201604-s17-one-xl-confirm | 187.72 | 10 | 200219 | 28.2 | 157.0 | 10 | 157.1 | 0 | True / True |
| 20261211-201734-s17-stock-xl-confirm | 180.03 | 10 | 200219 | 28.2 | 164.5 | 10 | 129.8 | 0 | True / True |
| 20261211-201905-s17-stock-screen-hold1 | 176.81 | 10 |  |  |  |  |  |  |  |
| 20261211-202013-s17-one-screen-hold1 | 183.77 | 10 |  |  |  |  |  |  |  |

## Greedy 48-prompt probe

Median decode includes log-probability collection. Exact answers match the entire token sequence from the temporally closest other stock probe. The last column is the median candidate/stock speed ratio on only those identical answers with aligned token counts. These ratios describe a selected subset of short responses.

| Run | Stock reference | Probe median tok/s | Exact / 48 | First-divergence % | Mean KL | Timed identical pairs | Identical-output speed ratio |
|---|---|---:|---:|---:|---:|---:|---:|
| s17-stock-full-a | s17-stock-full-b | 121.55 | 18 | 2.08 | 0.00963 | 18 | 1.007 |
| s17-one-full-fix | s17-stock-full-a | 124.85 | 16 | 2.45 | 0.01401 | 16 | 1.001 |
| s17-two-full-a | s17-stock-full-a | 119.65 | 16 | 2.48 | 0.01608 | 16 | 1.002 |
| s17-suffix-full-a | s17-stock-full-b | 125.9 | 16 | 2.33 | 0.01142 | 16 | 1.031 |
| s17-combined-full-a | s17-stock-full-b | 122.45 | 16 | 2.51 | 0.01107 | 16 | 1.007 |
| s17-stock-full-b | s17-stock-full-a | 121.2 | 18 | 2.08 | 0.00977 | 18 | 0.993 |
| s17-price2-full-a | s17-stock-full-b | 123.5 | 16 | 2.18 | 0.0127 | 16 | 1.002 |
| s17-price4-full-a | s17-stock-full-d | 122.9 | 13 | 2.64 | 0.013 | 13 | 0.942 |
| s17-bounded-full-a | s17-stock-full-d | 120.85 | 17 | 2.1 | 0.01004 | 17 | 0.991 |
| s17-stock-full-d | s17-stock-full-b | 125.6 | 14 | 2.35 | 0.01266 | 14 | 1.04 |
| s17-win128-full-b | s17-stock-full-d | 121.65 | 12 | 2.85 | 0.01692 | 12 | 0.99 |
| s17-win512-full-b | s17-stock-full-d | 126.8 | 9 | 3.12 | 0.01105 | 9 | 1.01 |
| s17-edges-full-a | s17-stock-full-vocab | 124.6 | 15 | 2.46 | 0.01121 | 15 | 0.984 |
| s17-reject-full-a | s17-stock-full-vocab | 122.55 | 13 | 2.76 | 0.02005 | 13 | 0.982 |
| s17-vocab12288-full-a | s17-stock-full-vocab | 122.5 | 11 | 3.07 | 0.0112 | 11 | 0.974 |
| s17-vocab4096-full-a | s17-stock-full-vocab | 123.55 | 18 | 2.24 | 0.01786 | 18 | 1.003 |
| s17-stock-full-vocab | s17-stock-full-confirm | 124.2 | 14 | 2.39 | 0.0119 | 14 | 0.987 |
| s17-skip2-full-a | s17-stock-full-vocab | 118.75 | 16 | 2.29 | 0.00848 | 16 | 0.9 |
| s17-skip4-full-a | s17-stock-full-vocab | 95.05 | 15 | 2.53 | 0.01945 | 15 | 0.74 |
| s17-k8v4-full-a | s17-stock-full-vocab | 133.8 | 13 | 2.76 | 0.01812 | 13 | 1.083 |
| s17-k8v5-full-a | s17-stock-full-confirm | 122.85 | 15 | 2.39 | 0.0138 | 15 | 0.984 |
| s17-nvfp4kv-full-a | s17-stock-full-confirm | 122.85 | 9 | 3.33 | 0.02349 | 9 | 0.979 |
| s17-stock-full-confirm | s17-stock-full-vocab | 124.4 | 14 | 2.39 | 0.01321 | 14 | 1.013 |
| s17-one-full-confirm | s17-stock-full-confirm | 123.65 | 12 | 2.63 | 0.01172 | 12 | 1.005 |
| s17-two-full-confirm | s17-stock-full-confirm | 122.0 | 13 | 2.71 | 0.01116 | 13 | 0.995 |
| s17-combined-full-confirm | s17-stock-full-confirm | 124.5 | 15 | 2.38 | 0.01012 | 15 | 0.98 |
| s17-edges-full-confirm | s17-stock-full-confirm | 126.3 | 12 | 2.96 | 0.01106 | 12 | 1.007 |
| s17-vocab4096-full-confirm | s17-stock-full-confirm | 126.45 | 13 | 2.62 | 0.01294 | 13 | 1.005 |
| s17-vocab12288-full-confirm | s17-stock-full-confirm | 127.4 | 14 | 2.7 | 0.01364 | 14 | 0.999 |

## Independent workload

Thirteen previously unused prompts, a 192-token maximum, no log-probability collection, the same request order on every fresh engine, and four exact JSON-array checks. Aggregate decode divides total generated tokens by total reported decode time. Wall time includes prompt evaluation. Three further SQL tasks have post-hoc fixture checks below. The remaining six outputs have timings and raw text.

| Run | Tokens | Decode tok/s | Sum of wall seconds | JSON checks / 4 |
|---|---:|---:|---:|---:|
| s17-stock-screen-hold1 | 1727 | 160.88 | 13.42 | 4 |
| s17-one-screen-hold1 | 1698 | 154.52 | 13.61 | 4 |

The paired comparison uses the stock run in the same holdout round. The prompt median gives each task one vote. Exact text counts compare all thirteen answers, including truncation at the common generation limit.

| Candidate | Stock | Median prompt decode ratio | Identical text / 13 | Median identical-text decode ratio |
|---|---|---:|---:|---:|
| s17-one-screen-hold1 | s17-stock-screen-hold1 | 0.969 | 5 | 1.003 |

Each domain cell below is the candidate/stock decode ratio after summing generated tokens and decode milliseconds within that domain. Each ratio uses the control in the same round.

| Candidate | SQL (3) | Python (2) | TypeScript (1) | Prose (3) | Structured (4) |
|---|---:|---:|---:|---:|---:|
| s17-one-screen-hold1 | 0.942 | 0.946 | 1.006 | 0.956 | 1.008 |

## SQL answer checks on the independent workload

These checks were added after inspecting the opening stock answers. They execute the first query on read-only, in-memory fixtures with two sensors, tied timestamps, two accounts and multiple ledger entries on one day. Formatting and extra prose are ignored. The PostgreSQL task is graded on rows and its tie-breaker in SQLite when its syntax is supported. These small fixtures test specific behaviors. The other six code and prose tasks have timing and raw text only.

| Run | Sensor changes | Two latest orders | Daily balances |
|---|---|---|---|
| s17-stock-screen-hold1 | SQL error: misuse of window function LAG() | pass | pass |
| s17-one-screen-hold1 | SQL error: misuse of window function LAG() | pass | different rows or projection |
