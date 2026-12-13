"""HTML/CSS for the card reader. Pure presentation: no model logic here."""

import streamlit as st

CSS = """
<style>
.fx-stage{display:flex;flex-wrap:wrap;gap:20px;background:#141B34;border-radius:18px;padding:20px;color:#fff}
.fx-lane{position:relative;flex:1 1 340px;height:236px;overflow:hidden}
.fx-card{position:absolute;left:50%;top:6px;width:min(320px,100%);height:202px;margin-left:max(-160px,-50%);box-sizing:border-box;
  padding:20px 22px;border-radius:14px;background:linear-gradient(135deg,#3552D1 0%,#2740B0 45%,#172668 100%);
  box-shadow:0 14px 28px rgba(0,0,0,.45)}
.fx-chip{width:42px;height:31px;border-radius:6px;
  background:linear-gradient(90deg,transparent 48%,#9C7A2B 49%,#9C7A2B 52%,transparent 53%),
  linear-gradient(0deg,transparent 46%,#9C7A2B 47%,#9C7A2B 52%,transparent 53%),#E2C36B}
.fx-num{margin-top:18px;font-size:21px;letter-spacing:3px;white-space:nowrap;opacity:.85}
.fx-amt{margin-top:8px;font-size:34px;font-weight:700;line-height:1.1;font-variant-numeric:tabular-nums}
.fx-meta{display:flex;justify-content:space-between;margin-top:8px;font-size:13px;color:#C9D2F5}
.fx-rail{position:absolute;left:0;right:0;bottom:8px;height:30px;border-radius:8px;background:#0A0F22;
  border-top:3px solid #5A6690}
.fx-light{position:absolute;top:12px;left:50%;width:54px;height:5px;margin-left:-27px;border-radius:3px;background:var(--tone)}
.fx-screen{flex:1 1 240px;display:flex;flex-direction:column;justify-content:center;border-radius:12px;
  padding:18px 22px;background:var(--screen);border:2px solid var(--tone)}
.fx-verdict{font-size:30px;font-weight:800;line-height:1.15;color:var(--tone)}
.fx-row{display:flex;justify-content:space-between;gap:12px;margin-top:12px;font-size:15px;color:#E6EAF8}
.fx-row b{font-variant-numeric:tabular-nums;white-space:nowrap}
.fx-truth{margin-top:16px;padding-top:12px;border-top:1px solid rgba(255,255,255,.18);font-size:14px;color:#C9D2F5}
.fx-reading{display:none}
.fx-swipe .fx-card{animation:fx-swipe .95s cubic-bezier(.25,.8,.3,1) both}
.fx-swipe .fx-light{animation:fx-blink .95s steps(1) both}
.fx-swipe .fx-screen{animation:fx-wake .35s ease-out .8s both}
@keyframes fx-swipe{0%{transform:translateX(-520px) rotate(-5deg)}70%{transform:translateX(34px) rotate(1deg)}100%{transform:none}}
@keyframes fx-blink{0%,30%,60%{background:#F4C04E}15%,45%,75%{background:#0A0F22}90%{background:var(--tone)}}
@keyframes fx-wake{from{opacity:0;transform:translateY(8px)}to{opacity:1;transform:none}}
@media (prefers-reduced-motion:reduce){.fx-swipe *{animation:none!important}}
</style>
"""

TONES = {
    "approved": ("#4ADE9A", "#0F2E2C", "Approved"),
    "flagged": ("#FF7B7B", "#3A1830", "Flagged"),
    "split": ("#F4C04E", "#332A24", "Models disagree"),
}


def card_reader(record_id, amount, seconds, verdicts, actual_fraud, animate):
    """verdicts: list of (model name, score, threshold)."""
    flags = [score >= thr for _, score, thr in verdicts]
    state = "flagged" if all(flags) else "split" if any(flags) else "approved"
    tone, screen, title = TONES[state]
    rows = "".join(
        f'<div class="fx-row"><span>{name}</span><b>{"Fraud" if flag else "Legit"} &nbsp;{score:.3f}</b></div>'
        for (name, score, _), flag in zip(verdicts, flags)
    )
    hours, minutes = int(seconds // 3600), int(seconds % 3600 // 60)
    wrong = sum(flag != actual_fraud for flag in flags)
    outcome = ["Both models are right.", "One model is wrong.", "Both models are wrong."][wrong]
    st.html(
        CSS
        + f"""
<div class="fx-stage {'fx-swipe' if animate else ''}" data-record="{record_id}"
     style="--tone:{tone};--screen:{screen}">
  <div class="fx-lane">
    <div class="fx-card">
      <div class="fx-chip"></div>
      <div class="fx-num">&bull;&bull;&bull;&bull; &bull;&bull;&bull;&bull; &bull;&bull;&bull;&bull; &bull;&bull;&bull;&bull;</div>
      <div class="fx-amt">{amount:,.2f}</div>
      <div class="fx-meta"><span>Record {record_id}</span><span>{hours}h {minutes:02d}m into dataset</span></div>
    </div>
    <div class="fx-rail"><div class="fx-light"></div></div>
  </div>
  <div class="fx-screen" role="status">
    <div class="fx-verdict">{title}</div>
    {rows}
    <div class="fx-truth">Actual label: <b>{'fraud' if actual_fraud else 'legit'}</b>. {outcome}</div>
  </div>
</div>
"""
    )
