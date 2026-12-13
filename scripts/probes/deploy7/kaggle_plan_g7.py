#!/usr/bin/env python
"""S_g7 deployment step 3 (s7_step3.sh, step 6): writes runs/probes/deploy7/kaggle_plan_g7.md, the main session's Kaggle commands for
S_g7 (datasets create, kernels push, the smoke output checks, the submission and tick reminders), with the fixed quantities read from the
step's records. deploy5's kaggle_plan_g6p.py with S_g7's names, slots (S_g5's three + fwd48 = the ML48 final, added), records and the
combined estimator of TUNE R14 supplement 1 (its record when the main session has computed it, else PENDING). Reads records only; no
Kaggle call, no label.

    python kaggle_plan_g7.py --commit <deploy7 sha> --out runs/probes/deploy7/kaggle_plan_g7.md [--root /root/Enveda-CASMI-2026]
"""
import argparse
from datetime import datetime, timezone, timedelta
import hashlib
import json
from pathlib import Path

P = "runs/probes/deploy7"
P5 = "runs/probes/deploy5"
NEW = "outputs/bundles/casmi-v3-s3t17c-nn-g7"
SLUG = "chronoscop/casmi-v3-s3t17c-nn-g7"
BUILD = "build_g7"
DG, E, KG, FIN = f"{P}/dgates7", f"{P}/ext7", f"{P}/kaggle7", f"{P}/finals7"
ML48W = "runs/probes/tune1206/finals/ML48/w/final"
DOOR = "runs/probes/sg7/STEP3_DOOR.json"
R12 = f"{P}/r12/r12_g7.json"
COMB = f"{P}/combined/combined_g7.json"
SLOTS = ["ffwdl", "fwd48", "gfwd", "gfwd768"]
AZ = timezone(timedelta(hours=-7))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--commit", required=True, help="the deploy7 commit the notebook embeds")
    ap.add_argument("--out", required=True)
    ap.add_argument("--root", default="/root/Enveda-CASMI-2026")
    a = ap.parse_args()
    root = Path(a.root)

    def sha(path):
        h = hashlib.sha256()
        with open(root / path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 24), b""):
                h.update(chunk)
        return h.hexdigest()

    def load(path):
        return json.loads((root / path).read_text())

    bc, up = load(f"{P}/bundle_check7.json"), load(f"{KG}/bundle_upload_check.json")
    nd, sc = load(f"{KG}/notebook_diff.json"), load(f"{DG}/smoke_check.json")
    nbc = load(f"{KG}/local_nb_smoke_compare.json")
    ff, rd, wd = load(f"{P5}/ff_final/ff_final_check.json"), load(f"{E}/ext_read_g6.json"), load(R12)
    pv, fc = load(f"{ML48W}/provenance_final.json"), load(f"{FIN}/finals_check.json")
    door = load(DOOR)
    READ7 = door["reading"]
    comb = load(COMB) if (root / COMB).is_file() else None
    nb_sha, km_sha = sha(f"{BUILD}/kaggle_submission.ipynb"), sha(f"{BUILD}/kernel-metadata.json")
    bjson = bc["casmi_bundle_json_sha256"]
    rt = sc["runtime"]
    lines = rd["lines"]
    xl = "; ".join(f"{k} {v['mean_d']:+.5f} (line {v['line']:+.3f}, {'pass' if v['pass'] else 'FAIL'})" for k, v in lines.items()
                   if isinstance(v, dict) and "mean_d" in v and k != "X1 all")   # X1: report only (TUNE R14 supplement 1)
    wl = "; ".join(f"{k.split(':')[0]} {v.get('dEmax', v.get('statistic'))} ({'pass' if v['pass'] else 'FAIL'})" for k, v in wd["lines"].items())
    ci = wd["combined_input"]
    if comb is None:
        ctext = (f"**PENDING**：主会话照 R14 补记 1 跑一次 `combined_g7.py`（输入 d_ext {ci['d_ext']:+.6f}，SE_ext {ci['se_ext']:.6f}；d_cv / SE_cv 取 "
                 f"CV 读数的 HM[S_g7 − S_g5] L1）。不过即不上线。")
    else:
        ctext = (f"`{COMB}`（sha256 {sha(COMB)[:16]}…）：T {comb.get('T')}, SE_T {comb.get('SE_T')}, 下界 {comb.get('lower')}, "
                 f"外部非劣 {comb.get('ext_noninferior')} → **pass {comb.get('pass')}**（不过即不上线）")
    sr = rd.get("stop_rule") or {}
    fl = fc.get("T2_nets_seed_floor") or {}
    x0_ok = lines["X0 gate identity (131)"]["pass"]
    src_ok = lines["source estimate identical (S_g6 run: S arm = A' arm)"]["pass"]
    x1 = lines["X1 all"]["mean_d"]
    now = datetime.now(AZ).strftime("%Y-%m-%d %H:%M")
    t_nb = (nbc.get("timings") or {}).get("total_seconds")
    text = f"""# S_g7 上线：主会话要执行的 Kaggle 命令（s7_step3.sh 自动生成，{now} AZ）

STEP7_END = READY_FOR_KAGGLE 时写成。驱动没有做任何 Kaggle 操作：没上传、没 kernel push、没提交、没 git push，**也没有算合并估计量**。数字都取自下列记录文件；命令照 S_g6′ 的 kaggle_plan_g6p.md 换成 S_g7 的名字与四个槽（S_g5 的三个 + fwd48）。

## 0. 前提（全部满足才往下走）
- S_g7 的 CV 读数 `{READ7}`（sha256 {sha(READ7)[:16]}…）：门 `{DOOR}` = {door.get('decision')}（第 3 节对 S_g 的线全过）。
- **合并估计量（TUNE R14 补记 1，取代 R7-1 三条、R12 ① d12 ≥ +.001 与 X1）**：{ctext}
- 外部集读数（各一次）：`{E}/ext_read_g6.json`（sha256 {sha(f'{E}/ext_read_g6.json')[:16]}…，读数器 {rd['reader_sha256'][:16]}…）：{xl}（X1 {x1:+.5f} 只报告）；X0 {x0_ok}、来源相同 {src_ok}；A′ 停线统计量 {sr.get('statistic')}（阈值 {sr.get('threshold')} = max(36, 2 × n′ {sr.get('noise_floor')})，未触发）。`{R12}`（sha256 {sha(R12)[:16]}…）：{wl}；d12 {ci['d_ext']:+.6f}（SE {ci['se_ext']:.6f}，只报告 / 合并估计量的输入）。
- 四组 final 检查 `{FIN}/finals_check.json` pass {fc.get('pass')}（group-mean + 逐种子下限 {fl.get('floor')}：最低 {fl.get('min_delta')}）。
- Fable 上线前审查（设计、src diff = 无、bundle / finals / 本地闸 / 外部集记录）。
- **用户 push（kernel push 之前必须："每份提交的代码都在 GitHub"）**：deploy7（{a.commit[:7]}：上线脚本 + s7_step3.sh；src 与 deploy5 相同）、S_g7 训练管线的分支、deploy5、tune1206folds（ML48 新鲜折与 final 路径）、tune1206w2（ML48 的训练器）及 handoff 里列的其余分支：
  ```bash
  cd /root/Enveda-CASMI-2026 && git push origin main deploy7 deploy5 ffadd gnn768add gnnlong-step2 regaudit tune1206w2 tune1206folds sg6 <S_g7 管线分支>
  git ls-remote --heads origin deploy7        # 应为 {a.commit}
  ```

## 1. 固定量
| 项 | 值 |
|---|---|
| notebook | `{BUILD}/kaggle_submission.ipynb` sha256 `{nb_sha}`；嵌入 {nd['modules'][1]} 个模块，package sha256 `{nd.get('new_package_sha256')}`（= deploy7 {a.commit[:7]} 的 src/casmi 逐文件：{nd['new_sources_equal_git_commit']['equal']}）；对第 54 版只改 {', '.join(sorted(nd['changed']))} |
| kernel-metadata.json | sha256 `{km_sha}`；与第 54 版只差 bundle 数据集一行：chronoscop/casmi-v3-s3t17c-nn-gl → {SLUG}（`{KG}/notebook_diff.json` passes {nd['passes']}） |
| bundle | `{NEW}`，casmi_bundle.json sha256 `{bjson}`；上传 {up['upload_files']} 个文件，{up['upload_bytes']:,} 字节（{up['upload_gb']} GB），全部顶层普通文件（`{KG}/bundle_upload_check.json` passes {up['passes']}） |
| 四槽 | gfwd = GNN-long final 78758976…；gfwd768 = L768 final 2ebe3d6c…；ffwdl = FF-L24 final `{ff['best_pt_sha256']}`（第 {ff['best_pt_epoch']} 轮）；**fwd48（新加，add，参照 forward）= ML48 final `{pv['weights_sha256']}`（第 {pv['epoch']} 轮 = 末轮，`{ML48W}`）**；fwd_* 仍是生产 MLP |
| 本地闸 | `{DG}/smoke_check.json` pass {sc['pass']}；时长外推 (a) {rt['a_extrapolated_hours']:.2f} h、(b) {rt['b_extrapolated_hours']:.2f} h（线 6.0 h）；预计 Kaggle 冒烟 {rt['expected_kaggle_smoke_seconds (a)']:.0f} / {rt['expected_kaggle_smoke_seconds (b)']:.0f} s（硬线 1,303 s） |
| 本地 notebook 冒烟 | `{KG}/local_nb_smoke`（total {t_nb} s）；`local_nb_smoke_compare.json` passes {nbc['passes']}，`check_local_nb_smoke.json` 在 {KG} |
| 在任 | A 槽 S_g5 59534261（第 55 版，公榜 .438）；B′ 59101065（第 53 版，公榜 .435）。R14：S_g7 上线 → A = S_g7、B = S_g5 |

## 2. 上传 bundle（新 slug，用 create，不用 version）
```bash
cd /root/Enveda-CASMI-2026
K=.venv-kaggle-tools/bin/kaggle; G={KG}; mkdir -p $G/logs
.venv/bin/python /root/wt-deploy5/scripts/probes/deploy5/bundle_upload_check_g5.py --bundle {NEW} --dataset-id {SLUG} \\
  --json-sha {bjson} --out $G/bundle_upload_check.json                 # 结尾 "passes": true
$K datasets create -p {NEW} 2>&1 | tee $G/logs/dataset_create.log      # 默认私有：不加 -u；不加 -t
until $K datasets status {SLUG} 2>&1 | grep -qi ready; do sleep 60; done; $K datasets status {SLUG}
$K datasets files {SLUG} --csv --page-size 200 > $G/logs/dataset_files.csv
grep -v '^Warning' $G/logs/dataset_files.csv > $G/logs/dataset_files_clean.csv   # CLI 2.2.4 在第一行打版本警告
.venv/bin/python /root/wt-deploy5/scripts/probes/deploy5/bundle_upload_check_g5.py --bundle {NEW} --dataset-id {SLUG} \\
  --json-sha {bjson} --kaggle-files $G/logs/dataset_files_clean.csv --out $G/bundle_upload_check_kaggle.json   # "passes": true
```
- 过线：日志 {up['upload_files']} 行 `Upload successful`，最后 `Your private Dataset is being created`；status ready；清单 {up['upload_files']} 个同名文件、大小一致，不缺不多。
- 不要：对在任或其他已用 slug（casmi-v3-s3t17c-nn、casmi-v3-s3t17c-nn-gl、casmi-v3-s3t17c-nn-g5、casmi-v3-s3t17c-nn-g6p、pubchem / popularity / alias 四个）推新版本；不要上传 `-standin` / `-variant` / `-ref` 文件夹。
- 认证报错先看 token 过期时间（记忆 kaggle-oauth-refresh）。

## 3. kernel push（chronoscop/casmi26-v3-submission 的新版本，不建新 kernel）
```bash
cd /root/Enveda-CASMI-2026; K=.venv-kaggle-tools/bin/kaggle; G={KG}
sha256sum {BUILD}/kaggle_submission.ipynb {BUILD}/kernel-metadata.json   # {nb_sha[:16]}… / {km_sha[:16]}…
grep -n '"id"\\|s3t17c' {BUILD}/kernel-metadata.json                      # id chronoscop/casmi26-v3-submission；数据集 …-nn-g7
$K kernels push -p {BUILD} --accelerator NvidiaTeslaT4 2>&1 | tee $G/logs/kernel_push.log   # "Kernel version N successfully pushed"
```
- 第 2 节 ready 之后才 push。记下 N（接在第 55 / S_g6′ 未 push 的版本之后，以 Kaggle 显示为准）。
- 冒烟：占位集按 sha256 识别，只排 20 个分子；T4 预计约 {rt['expected_kaggle_smoke_seconds (a)'] / 60:.0f} 分钟，再加排队。

## 4. 冒烟输出核对（N = 第 3 节的版本号）
```bash
cd /root/Enveda-CASMI-2026; K=.venv-kaggle-tools/bin/kaggle; G={KG}; N=<版本号>
until $K kernels status chronoscop/casmi26-v3-submission 2>&1 | grep -qiE 'complete|error|cancel'; do sleep 120; done
$K kernels status chronoscop/casmi26-v3-submission                      # 要 COMPLETE
O=outputs/kaggle_v$N; $K kernels output chronoscop/casmi26-v3-submission -p $O   # CLI 只取最新版本：下载前确认 N 仍是最新版
(cd $O/_casmi_pkg && find . -name '*.py' -type f | sort | xargs sha256sum) > $G/logs/kaggle_v${{N}}_pkg_sha256.txt
CUDA_VISIBLE_DEVICES= .venv/bin/python runs/probes/gnnlong/step2/kaggle/smoke_compare.py --run $O --log $O/casmi26-v3-submission.log \\
  --ref-gl {KG}/local_nb_smoke --ref-aprime runs/probes/gnnlong/step2/dgates/SK_aprime --ref-kaggle outputs/kaggle_v54 \\
  --kaggle --embedded-sha $G/logs/kaggle_v${{N}}_pkg_sha256.txt --commit {a.commit} --out $G/kaggle_v${{N}}_smoke_compare.json
CASMI_REPO=$PWD CUDA_VISIBLE_DEVICES= PYTHONPATH=/root/wt-deploy5/src .venv/bin/python \\
  /root/wt-deploy5/scripts/probes/gnnlong_step2/check_gate_gl.py run $O --expect a_prime --threshold 0.8 --out $G/kaggle_v${{N}}_check_gate.json
python3 - $O/submission_manifest.json << 'EOF'
import json, sys
m = json.load(open(sys.argv[1])); t = m["timings"]; g = m.get("gnnlong") or {{}}; s = g.get("slot_scores") or {{}}
T = t["total_seconds"]; h = 3.5 + 400 * (T - 853.2) / 20 / 3600
slots = {{p: (all(v["positions_equal_forward2"].values()) and (v.get("finite_share") or 0) > 0.99) for p, v in s.items()}}
ok = h <= 6.0 and sorted(s) == {SLOTS!r} and all(slots.values()) and len({{v["rows"] for v in s.values()}}) == 1
print("total", T, "m3", t.get("m3_seconds"), "gl_scores", t.get("gl_scores_seconds"), "slots", slots, "extrapolated h", round(h, 2), "PASS" if ok else "STOP")
EOF
```
全部满足才提交：
1. kernel COMPLETE；日志有 `submission.csv validated`（400 行，m3 20，smoke_fallback 380）。
2. `smoke_compare.py` 退出 0（`"passes": true`）：无 Traceback / `falls back` / `scoring_error`；gnnlong enabled、active、strict、无回退、门 .8、20 个全 a_prime；别名三个活动数 > 0；来源偏移 fixed 且 o_gen = SK_aprime；第一名对 SK_aprime、本地 notebook 冒烟、第 54 版 Kaggle 冒烟都是 20 / 20；`_casmi_pkg` = git {a.commit[:7]}:src/casmi 逐文件。
3. `check_gate_gl.py run … --expect a_prime` 退出 0。
4. 上面的 python：四槽 gfwd / gfwd768 / ffwdl / fwd48 都在、位置与参照相同、有限比例 > .99、行数相同；时长 3.5 h + 400 × (T − 853.2) / 20 / 3600 ≤ 6.0 h，即冒烟 T ≤ 1,303 s（本地外推 {rt['expected_kaggle_smoke_seconds (a)']:.0f} s）。
- 任何一条不过：不提交，停下复查；不在 Kaggle 上试改。

## 5. 提交与读法（主会话在冒烟过后、提交前冻结读法并记 sha）
- 只在合并估计量 pass（`{COMB}`）且第 3 步其余线都过时提交（TUNE R14 补记 1）；公榜否决线 max(.400, .438 − .02) = .418（R14）；只动 A 槽，B 槽按 R14 = S_g5；公榜分除否决外不当证据；评分重跑报错 → 不换、查日志。
```bash
cd /root/Enveda-CASMI-2026; K=.venv-kaggle-tools/bin/kaggle; N=<版本号>
$K competitions submit enveda-CASMI26-molecule-id-mass-spectra -k chronoscop/casmi26-v3-submission -v $N -f submission.csv \\
  -m "S_g7: A' list for s* >= .8, S arm (GNN-long + L768 + FF-L24 + ML48 added slots, four S groups, 91 features) below (kernel v$N; bundle casmi-v3-s3t17c-nn-g7 json {bjson[:8]}; src deploy7 {a.commit[:7]})" \\
  2>&1 | tee {KG}/logs/submit.log
$K competitions submissions enveda-CASMI26-molecule-id-mass-spectra --csv 2>&1 | head -5   # 记提交号；评分重跑约 4–5 小时
```
- 提交前确认当天（UTC）还有提交次数。最后一份新提交 12-13 17:00 AZ；勾选最后调整 12-14 12:00 AZ（R14）。
- 出分后按读法判；换槽请用户在网页 Submissions 页换勾选并核对（恰好两份）。
"""
    out = Path(a.out)
    out.write_text(text, encoding="utf-8")
    print(f"wrote {out} ({len(text)} chars)")


if __name__ == "__main__":
    main()
