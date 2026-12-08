#!/usr/bin/env python3
"""10단계: 결과 모음. 사람이 눈으로 보고, 분석에 넘길 수 있게 한 폴더로 모은다 (GPU 불필요).

사용: python 07_review.py   (run_all.sh review)
결과: review/  와  review.zip
  review/gallery.html  교사가 만든 학습 데이터 레이아웃 (갈림길을 다 놓은 경우 / 못 놓은 경우 / 없는 경우)
  review/outputs.html  평가 입력별로 지금 모델(8B)과 학생의 실제 출력을 나란히 (04_eval이 출력을 저장한 경우)
  review/report.txt    데이터 수, 채택률과 거절 이유, 모델별 실패 속성과 규칙 위반, 갈림길 배치 실패 패턴
  review/summary.md, summary_human.md, distill_stats.json, config.sh  원본 사본

외부 패키지 없이 파이썬 기본 기능만 쓴다.
"""
import collections
import glob
import html
import json
import os
import random
import shutil
import zipfile

OUT = "review"
AREA_COLORS = {"spawn": "#2e86de", "combat": "#e74c3c", "danger": "#8e44ad", "goal": "#27ae60"}
THEME_BG = {"forest": "#e8f3e0", "grassland": "#f1f7d9", "desert": "#f7ecd0", "snow": "#eef3f8"}
RULE_KINDS = (("겹침: ", "path_overlap"), ("spawn과 goal이 너무", "spawn_goal_dist"), ("시작점", "spawn_pos"),
              ("끝점", "goal_pos"), ("spawn 또는 goal과 겹침", "zone_on_endpoint"), ("전투 영역끼리", "combat_overlap"),
              ("위험 구역이 다른", "danger_overlap"), ("갈림길", "branch"), ("너무 멂", "combat_far"),
              ("개수", "area_count"), ("범위 밖", "range"), ("맵 밖", "out_of_map"), ("짧음", "path_short"))


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def rule_kind(msg):
    for key, name in RULE_KINDS:
        if key in msg:
            return name
    return "other"


def pct(a, b):
    return f"{100 * a / b:.1f}%" if b else "-"


# ------------------------------------------------------------------ 그림 (SVG)
def svg_layout(d, size=300):
    s = size
    bg = THEME_BG.get(d.get("theme"), "#f0f0f0")
    parts = [f'<svg width="{s}" height="{s}" viewBox="0 0 {s} {s}" xmlns="http://www.w3.org/2000/svg">',
             f'<rect width="{s}" height="{s}" fill="{bg}" stroke="#bbb"/>']
    for i in range(1, 10):                                       # 0.1 간격 격자
        p = i * s / 10
        parts.append(f'<line x1="{p}" y1="0" x2="{p}" y2="{s}" stroke="#000" stroke-opacity="0.06"/>')
        parts.append(f'<line x1="0" y1="{p}" x2="{s}" y2="{p}" stroke="#000" stroke-opacity="0.06"/>')
    mp = d.get("main_path") or {}
    pts = mp.get("normalized_points") or []
    w = max(2.0, float(mp.get("path_width", 300)) / 80)
    if pts:
        poly = " ".join(f"{p['x'] * s:.1f},{p['y'] * s:.1f}" for p in pts)
        parts.append(f'<polyline points="{poly}" fill="none" stroke="#8d6e63" stroke-width="{w:.1f}" '
                     f'stroke-linecap="round" stroke-linejoin="round" opacity="0.85"/>')
        for p in pts:
            parts.append(f'<circle cx="{p["x"] * s:.1f}" cy="{p["y"] * s:.1f}" r="2.5" fill="#4e342e"/>')
    for b in d.get("branch_paths") or []:
        bp = b.get("normalized_points") or []
        if len(bp) < 2:
            continue
        bw = max(1.5, float(b.get("path_width", 200)) / 80)
        poly = " ".join(f"{q['x'] * s:.1f},{q['y'] * s:.1f}" for q in bp)
        parts.append(f'<polyline points="{poly}" fill="none" stroke="#b08968" stroke-width="{bw:.1f}" '
                     f'stroke-linecap="round" stroke-linejoin="round" opacity="0.9"/>')
        if b.get("path_type") != "shortcut":
            e = bp[-1]
            parts.append(f'<rect x="{e["x"] * s - 3:.1f}" y="{e["y"] * s - 3:.1f}" width="6" height="6" fill="#7f5539"/>')
    for a in d.get("areas") or []:
        c, r = a.get("normalized_center") or {}, float(a.get("normalized_radius", 0.05))
        col = AREA_COLORS.get(a.get("area_type"), "gray")
        cx, cy = c.get("x", 0) * s, c.get("y", 0) * s
        parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r * s:.1f}" fill="{col}" fill-opacity="0.3" '
                     f'stroke="{col}" stroke-width="2"/>')
        parts.append(f'<text x="{cx:.1f}" y="{cy - r * s - 3:.1f}" font-size="10" text-anchor="middle" '
                     f'fill="{col}" font-weight="bold">{html.escape(str(a.get("area_type")))}</text>')
    parts.append("</svg>")
    return "".join(parts)


def layout_caption(d):
    env = d.get("base_environment") or {}
    mp = d.get("main_path") or {}
    return (f'{d.get("theme")} · 나무 {env.get("tree_density", 0):.2f} 바위 {env.get("rock_density", 0):.2f} '
            f'풀 {env.get("grass_density", 0):.2f} · 길 너비 {mp.get("path_width", 0):.0f} · '
            f'전투 {cnt(d, "combat_count", "combat")} 위험 {cnt(d, "danger_count", "danger")} '
            f'갈림길 {d.get("branch_count", len(d.get("branch_paths") or []))}')


def cnt(d, key, area_type):
    """개수 필드가 있으면 그 값, 보정 후 레이아웃처럼 없으면 areas에서 센다."""
    return d[key] if key in d else sum(1 for a in d.get("areas") or [] if a.get("area_type") == area_type)


def request_text(row):
    msgs = row.get("messages") or []
    for m in msgs:
        if m.get("role") == "user":
            return m.get("content", "")
    return ""


def assistant_layout(row):
    msgs = row.get("messages") or []
    for m in reversed(msgs):
        if m.get("role") == "assistant":
            try:
                return json.loads(m["content"])
            except Exception:
                return None
    return None


def build_gallery(distill, distill_full, n_each=20, seed=0):
    full_by_id = {r["id"]: r for r in distill_full if r.get("source") != "edit"}
    base = [r for r in distill if r.get("source") != "edit"]
    with_branch = [r for r in base if (assistant_layout(r) or {}).get("branch_count", 0) > 0]
    room = [r for r in with_branch if r["id"] in full_by_id]
    no_room = [r for r in with_branch if r["id"] not in full_by_id]
    no_branch = [r for r in base if (assistant_layout(r) or {}).get("branch_count", 0) == 0]
    rng = random.Random(seed)
    groups = [("갈림길을 코드가 다 놓은 경우 (학습 버전에도 들어감)", rng.sample(room, min(n_each, len(room))), True),
              ("갈림길 개수는 정했지만 코드가 다 못 놓은 경우 (학습 버전에서 빠짐)", rng.sample(no_room, min(n_each, len(no_room))), False),
              ("갈림길 없는 경우", rng.sample(no_branch, min(n_each // 2, len(no_branch))), None)]
    cards = []
    for title, rows, ok in groups:
        cards.append(f"<h2>{html.escape(title)} <small>({len(rows)}개 표시)</small></h2><div class='grid'>")
        for r in rows:
            lay = assistant_layout(full_by_id[r["id"]]) if ok else assistant_layout(r)
            if not lay:
                continue
            req = request_text(r)
            req = req[req.find("[") :] if "[" in req else req
            cards.append(
                "<div class='card'>" + svg_layout(lay) +
                f"<div class='cap'>{html.escape(layout_caption(lay))}</div>"
                f"<div class='meta'>{html.escape(r['id'])} · {html.escape(r.get('source', ''))}</div>"
                f"<details><summary>입력 발화</summary><pre>{html.escape(req[:1500])}</pre></details>"
                f"<details><summary>뽑았던 속성</summary><pre>{html.escape(json.dumps(r.get('attrs'), ensure_ascii=False))}</pre></details>"
                "</div>")
        cards.append("</div>")
    page = ("<!doctype html><meta charset='utf-8'><title>증류 데이터 갤러리</title><style>"
            "body{font-family:-apple-system,sans-serif;margin:20px;color:#222}"
            ".grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(310px,1fr));gap:14px}"
            ".card{border:1px solid #ddd;border-radius:8px;padding:6px;background:#fff}"
            ".cap{font-size:12px;margin:4px 0}.meta{font-size:11px;color:#888}"
            "pre{white-space:pre-wrap;font-size:11px;background:#f7f7f7;padding:6px}"
            "</style><h1>교사가 만든 학습 데이터 (학생이 배운 레이아웃)</h1>"
            "<p>점은 메인 길의 꺾이는 지점, 옅은 갈색 선은 갈림길, 네모는 막다른 끝. "
            "파랑 spawn, 빨강 combat, 보라 danger, 초록 goal. y축은 아래로 갈수록 커짐.</p>"
            + "".join(cards))
    return page, dict(base=len(base), with_branch=len(with_branch), room=len(room), no_room=len(no_room),
                      no_branch=len(no_branch))


# ------------------------------------------------------------------ 분석 보고서
def model_report(tag, res, eval_by_id):
    recs = res.get("records") or []
    lines = [f"\n## {tag}  (문항 {len(recs)})"]
    if not recs:
        return lines
    n = len(recs)
    lines.append(f"JSON 정상 {pct(sum(r.get('json_ok', False) for r in recs), n)} · "
                 f"보정 전 규칙 통과 {pct(sum(r.get('raw_valid', False) for r in recs), n)} · "
                 f"보정 후 통과 {pct(sum(r.get('after_fix_ok', False) for r in recs), n)}")
    miss, seen = collections.Counter(), collections.Counter()
    for r in recs:
        for k, v in (r.get("intent") or {}).items():
            seen[k] += 1
            miss[k] += (not v)
    lines.append("의도 실패(속성: 실패/판정): " + ", ".join(f"{k} {miss[k]}/{seen[k]}" for k in sorted(seen, key=lambda k: -miss[k])))
    rk = collections.Counter(rule_kind(e) for r in recs for e in (r.get("rule_errors") or []))
    lines.append("규칙 위반 종류: " + (", ".join(f"{k} {v}" for k, v in rk.most_common()) or "없음"))
    placed = [r for r in recs if "branch_placed" in r]
    if placed:
        bad = [r for r in placed if not r["branch_placed"]]
        lines.append(f"갈림길 배치: 시도 {len(placed)}, 실패 {len(bad)} ({pct(len(bad), len(placed))})")
        for key in ("branch", "shape", "count", "danger", "width", "size"):
            tot, fail = collections.Counter(), collections.Counter()
            for r in placed:
                v = (eval_by_id.get(r["id"]) or {}).get("attrs", {}).get(key)
                tot[v] += 1
                fail[v] += (not r["branch_placed"])
            lines.append(f"  실패율 by {key}: " + ", ".join(f"{v}={fail[v]}/{tot[v]}" for v in sorted(tot, key=str)))
        if tag in ("student_distilled", "teacher_tuned"):
            lines.append("  실패 문항(최대 25):")
            for r in bad[:25]:
                a = (eval_by_id.get(r["id"]) or {}).get("attrs", {})
                lines.append(f"    {r['id']}: {json.dumps(a, ensure_ascii=False)}")
    full_br = [r for r in recs if r.get("has_branch")]
    if full_br:
        lines.append(f"(학습 버전) 갈림길 있는 출력 {len(full_br)}, 갈림길 규칙 통과 {pct(sum(r.get('branch_valid', False) for r in full_br), len(full_br))}")
    lat = [r["latency"] for r in recs if r.get("latency")]
    if lat:
        lines.append(f"응답 시간 평균 {sum(lat) / len(lat):.2f}초 (H100 기준)")
    return lines


def item_text(it):
    d = it.get("dialogue")
    if isinstance(d, dict) and d.get("player"):
        return f"[NPC] {d.get('npc', '')}\n[Player] {d['player']}"
    if isinstance(d, list):
        return "\n".join(f"[{t.get('speaker')}] {t.get('text')}" for t in d)
    return "\n".join(f"{i + 1}) {a}" for i, a in enumerate(it.get("answers") or []))


def badge(ok, text):
    col = "#27ae60" if ok else "#c0392b"
    return f"<span style='color:{col};font-weight:600'>{html.escape(text)}</span>"


def model_cell(rec):
    if not rec:
        return "<div class='cell'>결과 없음</div>"
    if not rec.get("json_ok"):
        return "<div class='cell'>" + badge(False, "JSON 깨짐") + "</div>"
    lay = rec.get("output_fixed") or rec.get("output_raw")
    bad = [k for k, v in (rec.get("intent") or {}).items() if not v]
    parts = ["<div class='cell'>", svg_layout(lay, 260) if lay else "",
             f"<div class='cap'>{html.escape(layout_caption(lay))}</div>" if lay else ""]
    if rec.get("has_attrs", True):
        parts.append("<div>" + (badge(True, "의도 반영") if not bad else badge(False, "의도 실패: " + ", ".join(bad))) + "</div>")
    if rec.get("rule_errors"):
        parts.append("<div>" + badge(False, "보정 전 규칙 위반 " + str(len(rec["rule_errors"]))) + "</div>")
    if "branch_placed" in rec:
        parts.append("<div>" + badge(rec["branch_placed"], "갈림길 다 놓음" if rec["branch_placed"] else "갈림길 덜 놓음") + "</div>")
    parts.append("<div>" + badge(rec.get("after_fix_ok", False), "보정 후 통과" if rec.get("after_fix_ok") else "보정 후 실패") + "</div>")
    if rec.get("fix_notes"):
        parts.append("<details><summary>보정 내역</summary><pre>" + html.escape("\n".join(map(str, rec["fix_notes"]))) + "</pre></details>")
    parts.append("</div>")
    return "".join(parts)


def build_outputs(results, pairs, n_show=40, seed=0):
    """평가 입력별로 여러 모델의 실제 출력(보정 후)을 나란히 보여준다. 학생이 틀린 문항을 먼저 보여준다."""
    sections = []
    for title, eval_by_id, (left, right) in pairs:
        L, R = results.get(left), results.get(right)
        if not L or not R:
            continue
        lrec = {r["id"]: r for r in L.get("records", [])}
        rrec = {r["id"]: r for r in R.get("records", [])}
        if not any("output_fixed" in r or "output_raw" in r for r in rrec.values()):
            sections.append(f"<h2>{html.escape(title)}</h2><p>이 결과에는 모델 출력이 저장돼 있지 않습니다. "
                            "새 04_eval.py로 다시 평가하면 생깁니다.</p>")
            continue
        ids = [i for i in eval_by_id if i in rrec]
        bad = [i for i in ids if not rrec[i].get("after_fix_ok") or rrec[i].get("branch_placed") is False]
        good = [i for i in ids if i not in bad]
        rng = random.Random(seed)
        pick = bad[:n_show] + rng.sample(good, min(len(good), max(0, n_show - len(bad))))
        rows = []
        for i in pick:
            it = eval_by_id[i]
            rows.append("<tr><td class='inp'><b>" + html.escape(i) + "</b><pre>" + html.escape(item_text(it)[:900]) + "</pre>"
                        + (f"<details><summary>뽑았던 속성</summary><pre>{html.escape(json.dumps(it.get('attrs'), ensure_ascii=False))}</pre></details>"
                           if it.get("attrs") else "") + "</td>"
                        f"<td>{model_cell(lrec.get(i))}</td><td>{model_cell(rrec.get(i))}</td></tr>")
        sections.append(f"<h2>{html.escape(title)} <small>(학생이 틀린 {len(bad)}개를 먼저, 전체 {len(ids)}개 중 {len(pick)}개)</small></h2>"
                        f"<table><tr><th>입력</th><th>{html.escape(left)}</th><th>{html.escape(right)}</th></tr>" + "".join(rows) + "</table>")
    page = ("<!doctype html><meta charset='utf-8'><title>모델 출력 비교</title><style>"
            "body{font-family:-apple-system,sans-serif;margin:20px;color:#222}table{border-collapse:collapse}"
            "td,th{border:1px solid #ddd;padding:6px;vertical-align:top}td.inp{max-width:300px}"
            ".cell{font-size:12px}.cap{font-size:11px;margin:3px 0}"
            "pre{white-space:pre-wrap;font-size:11px;background:#f7f7f7;padding:6px}"
            "</style><h1>평가 입력별 모델 출력 (앱과 같은 보정 후)</h1>"
            "<p>파랑 spawn, 빨강 combat, 보라 danger, 초록 goal. 옅은 갈색 선은 코드가 놓은 갈림길.</p>"
            + ("".join(sections) or "<p>비교할 결과가 없습니다.</p>"))
    return page


def main():
    if os.path.exists(OUT):
        shutil.rmtree(OUT)
    os.makedirs(OUT)
    for src in ("results/summary.md", "results/summary_human.md", "data/distill_stats.json", "config.sh"):
        if os.path.exists(src):
            shutil.copy(src, OUT)

    eval_rows = read_jsonl("data/eval.jsonl")
    eval_by_id = {r["id"]: r for r in eval_rows}
    distill, distill_full = read_jsonl("data/distill.jsonl"), read_jsonl("data/distill_full.jsonl")

    rep = ["# 지식 증류 결과 분석 (Claude 전달용)", "\n## 데이터 수"]
    for p in sorted(glob.glob("data/*.jsonl")):
        rows = read_jsonl(p)
        src = collections.Counter(r.get("source", "-") for r in rows)
        rep.append(f"{p}: {len(rows)}줄  source={dict(src)}")
    if os.path.exists("data/distill_stats.json"):
        rep.append("\n## distill_stats.json\n" + open("data/distill_stats.json", encoding="utf-8").read())

    page, cov = build_gallery(distill, distill_full)
    with open(f"{OUT}/gallery.html", "w", encoding="utf-8") as f:
        f.write(page)
    full_ids = {r["id"] for r in distill_full if r.get("source") != "edit"}
    keep = [r for r in distill if r["id"].replace("-edit", "") in full_ids or
            (assistant_layout(r) or {}).get("branch_count", 0) == 0]
    rep.append("\n## 갈림길 배치 가능 여부로 거르면 (1순위 개선안)")
    rep.append(f"기본 버전 학습 예시(수정 예시 제외) {cov['base']}개 중 갈림길 있음 {cov['with_branch']}개: "
               f"코드가 다 놓음 {cov['room']}, 못 놓음 {cov['no_room']} ({pct(cov['no_room'], cov['with_branch'])})")
    rep.append(f"distill.jsonl 전체 {len(distill)}줄 → 거른 뒤 {len(keep)}줄 (갈림길 없는 예시와 배치 가능한 예시만 남김)")

    rep.append("\n# 모델별 분석 (results/*.json)")
    for p in sorted(glob.glob("results/*.json")):
        tag = os.path.basename(p)[:-5]
        try:
            res = json.load(open(p, encoding="utf-8"))
        except Exception as e:
            rep.append(f"\n## {tag}: 읽기 실패 {e}")
            continue
        rep += model_report(tag, res, eval_by_id)
    for p in ("data/distill_rejected.jsonl", "data/dpo_pairs.jsonl"):
        if os.path.exists(p):
            rep.append(f"{p}: {len(read_jsonl(p))}줄")
    with open(f"{OUT}/report.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(rep) + "\n")

    results = {}
    for p in glob.glob("results/*.json"):
        try:
            results[os.path.basename(p)[:-5]] = json.load(open(p, encoding="utf-8"))
        except Exception:
            pass
    human_by_id = {r["id"]: r for r in read_jsonl("data/eval_human.jsonl")}
    page = build_outputs(results, [
        ("평가 입력 (기본 버전)", eval_by_id, ("baseline_current", "student_distilled")),
        ("사람이 쓴 입력", human_by_id, ("baseline_current_human", "student_distilled_human")),
    ])
    with open(f"{OUT}/outputs.html", "w", encoding="utf-8") as f:
        f.write(page)

    with zipfile.ZipFile("review.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for name in os.listdir(OUT):
            z.write(os.path.join(OUT, name), arcname=f"review/{name}")
    print("\n".join(rep[:12]))
    print(f"\n완료: {OUT}/gallery.html, {OUT}/outputs.html, {OUT}/report.txt → review.zip ({os.path.getsize('review.zip') // 1024} KB)")


if __name__ == "__main__":
    main()
