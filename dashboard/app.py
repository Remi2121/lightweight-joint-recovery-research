import gradio as gr

# UI-only demonstration:
# Replace the placeholder values in analyze_video() with your model's real outputs.

CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
  --ink: #17133f;
  --muted: #6f7192;
  --purple: #6338df;
  --line: #e8e7f5;
}
.gradio-container {
  font-family: 'Inter', sans-serif !important;
  background: #f5f5ff !important;
  max-width: 1650px !important;
}
main.contain {
  max-width: 100% !important;
}
#app-header {
  background: linear-gradient(110deg, #5727b9 0%, #5542d7 55%, #3936b8 100%);
  color: white;
  padding: 25px 32px;
  border-radius: 0 0 22px 22px;
  margin: 0 0 22px 0;
  box-shadow: 0 10px 28px rgba(78, 55, 180, .18);
}
.header-row { display:flex; align-items:center; justify-content:space-between; gap:18px; }
.brand { display:flex; align-items:center; gap:18px; }
.brand-icon {
  width:58px; height:58px; border-radius:17px; display:grid; place-items:center;
  background:rgba(255,255,255,.18); font-size:30px;
}
.brand h1 { margin:0; font-size:27px; font-weight:800; letter-spacing:-.7px; }
.brand p { margin:5px 0 0; color:#e3ddff; font-size:13px; }
.status {
  border:1px solid rgba(123,255,205,.7); color:#eafff5; background:rgba(20,160,120,.2);
  padding:10px 16px; border-radius:30px; font-size:13px; font-weight:700;
}
.panel {
  background:#fff !important; border:1px solid var(--line); border-radius:19px;
  padding:20px; box-shadow:0 7px 24px rgba(53,46,130,.06);
  height:100%;
}
.panel-title { color:var(--ink); font-size:20px; font-weight:800; margin:0 0 16px; }
.panel-title span { color:#6946e8; margin-right:9px; }
.upload-hint {
  border:2px dashed #a99aff; border-radius:16px; background:#f8f6ff;
  padding:25px 12px; text-align:center; color:#5e4bd1;
}
.upload-hint .big { font-size:36px; margin-bottom:7px; }
.upload-hint strong { display:block; color:#211a58; font-size:16px; }
.upload-hint small { display:block; color:#77769a; margin-top:7px; }
.pill {
  display:inline-block; margin-top:13px; padding:6px 13px; border-radius:20px;
  background:#e9e4ff; color:#5c43ce; font-size:11px; font-weight:700;
}
#analyze-btn button {
  background:linear-gradient(100deg,#8750f4,#5428d5) !important;
  border:0 !important; color:white !important; border-radius:13px !important;
  font-weight:700 !important; min-height:54px; box-shadow:0 7px 15px rgba(94,54,220,.2);
}
.metric-grid { display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:13px; margin-bottom:16px; }
.metric {
  border-radius:17px; padding:17px 16px; min-height:132px; border:1px solid transparent;
}
.metric .label { color:#4e4d70; font-size:12px; font-weight:700; margin-bottom:12px; }
.metric .value { color:#211a58; font-size:27px; font-weight:800; letter-spacing:-.7px; overflow-wrap:anywhere; }
.metric .symbol { font-size:22px; margin-right:7px; }
.metric.purple { background:#f0eaff; border-color:#e3d8ff; }
.metric.blue { background:#e8f3ff; border-color:#d6eaff; }
.metric.green { background:#e6fbf2; border-color:#d2f4e5; }
.metric.orange { background:#fff4e2; border-color:#ffebc9; }
.metric.purple .symbol, .metric.purple .value { color:#6035d6; }
.metric.blue .symbol, .metric.blue .value { color:#1760c9; }
.metric.green .symbol, .metric.green .value { color:#159764; }
.metric.orange .symbol, .metric.orange .value { color:#d88713; }
.subpanel {
  background:#fff !important; border:1px solid var(--line); border-radius:17px; padding:17px;
  box-shadow:0 4px 15px rgba(53,46,130,.04);
}
.sub-title { font-size:16px; color:var(--ink); font-weight:800; margin:0 0 13px; }
.conf-track { background:#e9e5f8; height:11px; border-radius:20px; overflow:hidden; }
.conf-fill { height:100%; width:94.5%; background:linear-gradient(90deg,#9255f5,#5428d5); border-radius:20px; }
.recovery-note {
  background:#f2edff; border-radius:13px; padding:14px; display:flex; gap:12px; align-items:center;
}
.recovery-check {
  flex:0 0 38px; width:38px; height:38px; border-radius:50%; background:#8350ed;
  color:white; display:grid; place-items:center; font-size:21px;
}
#footer { color:#8584a4; font-size:11px; text-align:center; padding:17px 5px 5px; }
@media (max-width: 850px) {
  .metric-grid { grid-template-columns:repeat(2,minmax(0,1fr)); }
  .brand h1 { font-size:20px; }
  #app-header { padding:20px; }
}

/* Force the light design regardless of the browser/OS dark-mode preference
   (Gradio auto-applies a .dark class + its own dark background variables). */
.dark, .dark .gradio-container {
  background: #f5f5ff !important;
}
.dark .panel, .dark .subpanel {
  background: #fff !important;
}
.dark .panel-title, .dark .sub-title, .dark .metric .value {
  color: var(--ink) !important;
}
.dark .upload-hint {
  background: #f8f6ff !important;
  border-color: #a99aff !important;
}

/* Gradio 6 wraps every gr.HTML block in its own ".styler" div with a
   dark default background, independent of the .panel/.subpanel
   backgrounds above -- this was the actual cause of the dark bars
   behind each section title. Making it transparent lets the real
   panel background show through everywhere. */
.styler {
  background: transparent !important;
}

/* The upload dropzone's placeholder text defaults to white (assumes a
   dark box); ours is light lavender, so recolor it to match. */
.upload-hint .wrap {
  color: var(--ink) !important;
}

/* Gradio's own branding bar (Use via API / Built with Gradio / Settings)
   -- a real <footer> tag, distinct from our own custom #footer div. */
footer.svelte-zxu34v {
  display: none !important;
}
"""

HEADER = """
<div id="app-header">
  <div class="header-row">
    <div class="brand">
      <div class="brand-icon">🏃</div>
      <div>
        <h1>Human Action Recognition</h1>
        <p>Video-Based Action Classification with Joint Recovery</p>
      </div>
    </div>
    <div class="status">● &nbsp; System Ready</div>
  </div>
</div>
"""

def metric_cards(action="—", accuracy="—", confidence="—", recovered="—"):
    return f"""
    <div class="metric-grid">
      <div class="metric purple">
        <div class="label"><span class="symbol">🏃</span> Predicted Action</div>
        <div class="value">{action}</div>
      </div>
      <div class="metric blue">
        <div class="label"><span class="symbol">◎</span> Model Accuracy</div>
        <div class="value">{accuracy}</div>
      </div>
      <div class="metric green">
        <div class="label"><span class="symbol">▥</span> Confidence Score</div>
        <div class="value">{confidence}</div>
      </div>
      <div class="metric orange">
        <div class="label"><span class="symbol">♧</span> Joints Recovered</div>
        <div class="value">{recovered}</div>
      </div>
    </div>
    """

def analyze_video(video):
    if video is None:
        return (
            metric_cards(),
            None,
            '<div class="subpanel"><b>Please upload a video first.</b></div>'
        )

    # Placeholder demo values only. Connect your inference pipeline here.
    details = """
    <div class="subpanel">
      <div class="sub-title">◈ &nbsp; Confidence Analysis</div>
      <div style="display:flex;align-items:center;gap:14px">
        <div class="conf-track" style="flex:1"><div class="conf-fill"></div></div>
        <b style="color:#6035d6;font-size:19px">94.5%</b>
      </div>
      <div style="height:15px"></div>
      <div class="sub-title">⌘ &nbsp; Joint Recovery Details</div>
      <div class="recovery-note">
        <div class="recovery-check">✓</div>
        <div>
          <b style="color:#6035d6">12 joints recovered</b>
          <div style="color:#77769a;font-size:12px;margin-top:5px">
            Illustrative result: missing or occluded joints recovered by the system.
          </div>
        </div>
      </div>
      <p style="color:#8a89a7;font-size:11px;margin:12px 0 0">
        Demo placeholders — connect your model to display real results.
      </p>
    </div>
    """
    return metric_cards("Walking", "96.8%", "94.5%", "12"), video, details

with gr.Blocks(title="Human Action Recognition Dashboard", fill_width=True) as demo:
    gr.HTML(HEADER)

    with gr.Row(equal_height=True):
        with gr.Column(scale=1, min_width=290):
            with gr.Group(elem_classes=["panel"]):
                gr.HTML('<div class="panel-title"><span>☁</span> Video Input</div>')
                video_input = gr.Video(
                    show_label=False,
                    sources=["upload"],
                    format="mp4",
                    height=240,
                    elem_classes=["upload-hint"]
                )
                analyze_btn = gr.Button("▶   Analyze Video", variant="primary", elem_id="analyze-btn")
                gr.Markdown(
                    "<div style='color:#8887a5;font-size:11px;text-align:center'>"
                    "Upload a clip, then select Analyze Video.</div>"
                )

        with gr.Column(scale=3, min_width=520):
            with gr.Group(elem_classes=["panel"]):
                gr.HTML('<div class="panel-title"><span>▥</span> Analysis Results</div>')
                results_html = gr.HTML(metric_cards())
                with gr.Row(equal_height=True):
                    with gr.Column(scale=1):
                        with gr.Group(elem_classes=["subpanel"]):
                            gr.HTML('<div class="sub-title">▣ &nbsp; Video Preview</div>')
                            video_preview = gr.Video(
                                label="Uploaded video",
                                interactive=False,
                                height=300
                            )
                    with gr.Column(scale=1):
                        recovery_html = gr.HTML("""
                        <div class="subpanel">
                          <div class="sub-title">◈ &nbsp; Confidence Analysis</div>
                          <div style="color:#8584a4;font-size:13px">Results will appear here after analysis.</div>
                          <div style="height:24px"></div>
                          <div class="sub-title">⌘ &nbsp; Joint Recovery Details</div>
                          <div style="color:#8584a4;font-size:13px">Recovered joint count will appear here.</div>
                        </div>
                        """)

    gr.HTML("""
    <div id="footer">Human Action Recognition System &nbsp; | &nbsp; Final Year Research Project</div>
    """)

    analyze_btn.click(
        fn=analyze_video,
        inputs=[video_input],
        outputs=[results_html, video_preview, recovery_html]
    )

if __name__ == "__main__":
    demo.launch(
        theme=gr.themes.Soft(
            primary_hue="violet",
            secondary_hue="blue",
            neutral_hue="slate",
            radius_size="lg"
        ),
        css=CUSTOM_CSS
    )
