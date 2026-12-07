#!/usr/bin/env python
"""S_g5 deployment step 3 (s5_step3.sh, step 7): writes runs/probes/deploy5/kaggle_plan.md, the main session's Kaggle commands for S_g5
(datasets create, kernels push, the smoke output checks, the submission and tick reminders), with the fixed quantities read from the
step's records. S_g's runbook runs/probes/gnnlong/step2/kaggle_runbook.md sections b-f with S_g5's names. Reads records only; no Kaggle
call, no label.

    python kaggle_plan_g5.py --commit <deploy5 sha> --out runs/probes/deploy5/kaggle_plan.md
"""
import argparse
from datetime import datetime, timezone, timedelta
import hashlib
import json
from pathlib import Path

ROOT = Path("/root/Enveda-CASMI-2026")
P = "runs/probes/deploy5"
NEW = "outputs/bundles/casmi-v3-s3t17c-nn-g5"
SLUG = "chronoscop/casmi-v3-s3t17c-nn-g5"
BUILD = "build_g5"
AZ = timezone(timedelta(hours=-7))


def sha(path):
    h = hashlib.sha256()
    with open(ROOT / path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def load(path):
    return json.loads((ROOT / path).read_text())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--commit", required=True, help="the deploy5 commit the notebook embeds")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    bc, up = load(f"{P}/bundle_check.json"), load(f"{P}/kaggle/bundle_upload_check.json")
    nd, sc = load(f"{P}/kaggle/notebook_diff.json"), load(f"{P}/dgates/smoke_check.json")
    nbc = load(f"{P}/kaggle/local_nb_smoke_compare.json")
    ff, rd, wd = load(f"{P}/ff_final/ff_final_check.json"), load(f"{P}/ext/ext_read_g5.json"), load(f"{P}/ext/world_g5.json")
    nb_sha, km_sha = sha(f"{BUILD}/kaggle_submission.ipynb"), sha(f"{BUILD}/kernel-metadata.json")
    bjson = bc["casmi_bundle_json_sha256"]
    rt = sc["runtime"]
    lines = rd["lines"]
    xl = "; ".join(f"{k} {v['mean_d']:+.5f} (line {v['line']:+.3f}, {'pass' if v['pass'] else 'FAIL'})" for k, v in lines.items()
                   if isinstance(v, dict) and "mean_d" in v)
    wl = "; ".join(f"{m} {wd['lines'][m]['d']:+.6f} ({'pass' if wd['lines'][m]['pass'] else 'FAIL'})" for m in ("cv", "ext"))
    now = datetime.now(AZ).strftime("%Y-%m-%d %H:%M")
    t_nb = (nbc.get("timings") or {}).get("total_seconds")
    text = f"""# S_g5 上线：主会话要执行的 Kaggle 命令（s5_step3.sh 自动生成，{now} AZ）

STEP3_END = READY_FOR_KAGGLE 时写成。驱动没有做任何 Kaggle 操作：没上传、没 kernel push、没提交、没 git push。数字都取自下列记录文件；命令照 S_g 的 runbook（`runs/probes/gnnlong/step2/kaggle_runbook.md` b–f 节）换成 S_g5 的名字。

## 0. 前提（全部满足才往下走）
- 外部集读数（各一次）：`{P}/ext/ext_read_g5.json`（sha256 {sha(f'{P}/ext/ext_read_g5.json')[:16]}…，读数器 {rd['reader_sha256'][:16]}…）线全过：{xl}；X0 {lines['X0 gate identity (131)']['pass']}、来源相同 {lines['source estimate identical']['pass']}。世界模型 `{P}/ext/world_g5.json`（sha256 {sha(f'{P}/ext/world_g5.json')[:16]}…）：{wl}（ext2 只报告）。
- Fable 上线前审查（设计、src diff、bundle / finals / 本地闸 / 外部集记录）。
- **用户 push（kernel push 之前必须："每份提交的代码都在 GitHub"）**：deploy5（{a.commit[:7]}：src + 上线脚本 + s5_step3.sh）、ffadd、gnn768add（S_g5 训练链）及 handoff 里列的其余分支：
  ```bash
  cd /root/Enveda-CASMI-2026 && git push origin main deploy5 ffadd gnn768add gnnlong-step2 regaudit tune1206w2 tune1206folds sg6 nnrreg kcpu adductfeat
  git ls-remote --heads origin deploy5        # 应为 {a.commit}
  ```

## 1. 固定量
| 项 | 值 |
|---|---|
| notebook | `{BUILD}/kaggle_submission.ipynb` sha256 `{nb_sha}`；嵌入 {nd['modules'][1]} 个模块，package sha256 `{nd.get('new_package_sha256')}`（= deploy5 {a.commit[:7]} 的 src/casmi 逐文件：{nd['new_sources_equal_git_commit']['equal']}）；对第 54 版只改 {', '.join(sorted(nd['changed']))} |
| kernel-metadata.json | sha256 `{km_sha}`；与第 54 版只差 bundle 数据集一行：chronoscop/casmi-v3-s3t17c-nn-gl → {SLUG}（`{P}/kaggle/notebook_diff.json` passes {nd['passes']}） |
| bundle | `{NEW}`，casmi_bundle.json sha256 `{bjson}`；上传 {up['upload_files']} 个文件，{up['upload_bytes']:,} 字节（{up['upload_gb']} GB），全部顶层普通文件（`{P}/kaggle/bundle_upload_check.json` passes {up['passes']}） |
| 三槽 | gfwd = GNN-long final 78758976…；gfwd768 = L768 final 2ebe3d6c…；ffwdl = FF-L24 final `{ff['best_pt_sha256']}`（第 {ff['best_pt_epoch']} 轮，`{P}/ff_final/ff_final_check.json` pass {ff['pass']}） |
| 本地闸 | `{P}/dgates/smoke_check.json` pass {sc['pass']}；时长外推 (a) {rt['a_extrapolated_hours']:.2f} h、(b) {rt['b_extrapolated_hours']:.2f} h（线 6.0 h）；预计 Kaggle 冒烟 {rt['expected_kaggle_smoke_seconds (a)']:.0f} / {rt['expected_kaggle_smoke_seconds (b)']:.0f} s（硬线 1,303 s） |
| 本地 notebook 冒烟 | `{P}/kaggle/local_nb_smoke`（total {t_nb} s）；`local_nb_smoke_compare.json` passes {nbc['passes']}，`check_local_nb_smoke.json` 在 {P}/kaggle |
| 在任 | A 槽 S_g 59357310（kernel 第 54 版，公榜 .420）；B′ 59101065（第 53 版，公榜 .435） |

## 2. 上传 bundle（新 slug，用 create，不用 version）
```bash
cd /root/Enveda-CASMI-2026
K=.venv-kaggle-tools/bin/kaggle; G={P}/kaggle; mkdir -p $G/logs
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
- 不要：对在任或其他已用 slug（casmi-v3-s3t17c-nn、casmi-v3-s3t17c-nn-gl、pubchem / popularity / alias 四个）推新版本；不要上传 `-standin` / `-variant` / `-ref` 文件夹。
- 约 {up['upload_gb']} GB（S_g 的 bundle 为 1.81 GB，日志 `runs/probes/gnnlong/step2/kaggle/logs/dataset_create.log`）；认证报错先看 token 过期时间（记忆 kaggle-oauth-refresh）。

## 3. kernel push（chronoscop/casmi26-v3-submission 的新版本，不建新 kernel）
```bash
cd /root/Enveda-CASMI-2026; K=.venv-kaggle-tools/bin/kaggle; G={P}/kaggle
sha256sum {BUILD}/kaggle_submission.ipynb {BUILD}/kernel-metadata.json   # {nb_sha[:16]}… / {km_sha[:16]}…
grep -n '"id"\\|s3t17c' {BUILD}/kernel-metadata.json                      # id chronoscop/casmi26-v3-submission；数据集 …-nn-g5
$K kernels push -p {BUILD} --accelerator NvidiaTeslaT4 2>&1 | tee $G/logs/kernel_push.log   # "Kernel version N successfully pushed"
```
- 第 2 节 ready 之后才 push（否则可能挂到不完整的数据集）。记下 N（第 54 版之后的下一版）。
- 冒烟：占位集按 sha256 识别，只排 20 个分子；T4 预计约 {rt['expected_kaggle_smoke_seconds (a)'] / 60:.0f} 分钟，再加排队。

## 4. 冒烟输出核对（N = 第 3 节的版本号）
```bash
cd /root/Enveda-CASMI-2026; K=.venv-kaggle-tools/bin/kaggle; G={P}/kaggle; N=<版本号>
until $K kernels status chronoscop/casmi26-v3-submission 2>&1 | grep -qiE 'complete|error|cancel'; do sleep 120; done
$K kernels status chronoscop/casmi26-v3-submission                      # 要 COMPLETE
O=outputs/kaggle_v$N; $K kernels output chronoscop/casmi26-v3-submission -p $O   # CLI 只取最新版本：下载前确认 N 仍是最新版
(cd $O/_casmi_pkg && find . -name '*.py' -type f | sort | xargs sha256sum) > $G/logs/kaggle_v${{N}}_pkg_sha256.txt
CUDA_VISIBLE_DEVICES= .venv/bin/python runs/probes/gnnlong/step2/kaggle/smoke_compare.py --run $O --log $O/casmi26-v3-submission.log \\
  --ref-gl {P}/kaggle/local_nb_smoke --ref-aprime runs/probes/gnnlong/step2/dgates/SK_aprime --ref-kaggle outputs/kaggle_v54 \\
  --kaggle --embedded-sha $G/logs/kaggle_v${{N}}_pkg_sha256.txt --commit {a.commit} --out $G/kaggle_v${{N}}_smoke_compare.json
CASMI_REPO=$PWD CUDA_VISIBLE_DEVICES= PYTHONPATH=/root/wt-deploy5/src .venv/bin/python \\
  /root/wt-deploy5/scripts/probes/gnnlong_step2/check_gate_gl.py run $O --expect a_prime --threshold 0.8 --out $G/kaggle_v${{N}}_check_gate.json
python3 - $O/submission_manifest.json << 'EOF'
import json, sys
m = json.load(open(sys.argv[1])); t = m["timings"]; g = m.get("gnnlong") or {{}}; s = g.get("slot_scores") or {{}}
T = t["total_seconds"]; h = 3.5 + 400 * (T - 853.2) / 20 / 3600
slots = {{p: (all(v["positions_equal_forward2"].values()) and (v.get("finite_share") or 0) > 0.99) for p, v in s.items()}}
ok = h <= 6.0 and sorted(s) == ["ffwdl", "gfwd", "gfwd768"] and all(slots.values()) and len({{v["rows"] for v in s.values()}}) == 1
print("total", T, "m3", t.get("m3_seconds"), "gl_scores", t.get("gl_scores_seconds"), "slots", slots, "extrapolated h", round(h, 2), "PASS" if ok else "STOP")
EOF
```
全部满足才提交：
1. kernel COMPLETE；日志有 `submission.csv validated`（400 行，m3 20，smoke_fallback 380）。
2. `smoke_compare.py` 退出 0（`"passes": true`）：无 Traceback / `falls back` / `scoring_error`；有 `official-key counts (popularity alias)`；gnnlong enabled、active、strict、无回退、门 .8、20 个全 a_prime；别名三个活动数 > 0；来源偏移 fixed 且 o_gen = SK_aprime；第一名对 SK_aprime、本地 notebook 冒烟、第 54 版 Kaggle 冒烟都是 20 / 20；`_casmi_pkg` = git {a.commit[:7]}:src/casmi 逐文件。
3. `check_gate_gl.py run … --expect a_prime` 退出 0（两臂列表至少一处不同 = S 臂确实算了）。
4. 上面的 python：三槽 gfwd / gfwd768 / ffwdl 都在、位置与参照相同、有限比例 > .99、行数相同；时长 3.5 h + 400 × (T − 853.2) / 20 / 3600 ≤ 6.0 h，即冒烟 T ≤ 1,303 s（本地外推 {rt['expected_kaggle_smoke_seconds (a)']:.0f} s）。
- 只报告：25 名整表与各参照相同的个数（T4 浮点差）、S 臂文件对本地冒烟的第一名相同数、m3 时长对第 54 版的倍数。
- 任何一条不过：不提交，停下复查；不在 Kaggle 上试改。

## 5. 提交与读法（主会话在冒烟过后、提交前冻结读法并记 sha）
- FFADD 登记附录 C：公榜 ≤ .400（= S_g .420 − .02）不换；只动 A 槽（59357310 → 新提交），B′ 59101065 不动。读法由主会话在提交前冻结并记 sha（参照 S_g 的 `runs/probes/gnnlong/step2/kaggle/reading_rule.md`：评分重跑报错 → 不换、查日志；公榜分除否决外不当证据）。
```bash
cd /root/Enveda-CASMI-2026; K=.venv-kaggle-tools/bin/kaggle; N=<版本号>
$K competitions submit enveda-CASMI26-molecule-id-mass-spectra -k chronoscop/casmi26-v3-submission -v $N -f submission.csv \\
  -m "S_g5: A' list for s* >= .8, S arm (GNN-long + L768 + FF-L24 slots, four S groups) below (kernel v$N; bundle casmi-v3-s3t17c-nn-g5 json {bjson[:8]}; src deploy5 {a.commit[:7]})" \\
  2>&1 | tee {P}/kaggle/logs/submit.log
$K competitions submissions enveda-CASMI26-molecule-id-mass-spectra --csv 2>&1 | head -5   # 记提交号；评分重跑约 4–5 小时
```
- 提交前确认当天（UTC）还有提交次数；维护窗口 12-08 11:15–13:15 AZ 前后避开评分重跑的关键时段。
- 出分后按读法判；换槽请用户在网页 Submissions 页换勾选并核对（恰好两份：新提交 + 59101065，或不换时 59357310 + 59101065）。
"""
    out = Path(a.out)
    out.write_text(text, encoding="utf-8")
    print(f"wrote {out} ({len(text)} chars)")


if __name__ == "__main__":
    main()
