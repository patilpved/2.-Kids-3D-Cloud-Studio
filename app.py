import os, asyncio, random
import gradio as gr
import torch, edge_tts
from diffusers import AnimateDiffPipeline, MotionAdapter, EulerDiscreteScheduler
from diffusers.utils import export_to_video
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from moviepy.editor import VideoFileClip, AudioFileClip, concatenate_videoclips

device = "cuda" if torch.cuda.is_available() else "cpu"

step = 4
repo = "ByteDance/AnimateDiff-Lightning"
ckpt = f"animatediff_lightning_{step}step_diffusers.safetensors"
adapter = MotionAdapter().to(device, torch.float16)
adapter.load_state_dict(load_file(hf_hub_download(repo, ckpt), device=device))

pipe = AnimateDiffPipeline.from_pretrained("emilianJR/epiCRealism", motion_adapter=adapter, torch_dtype=torch.float16).to(device)
pipe.scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config, timestep_spacing="trailing", beta_schedule="linear")
pipe.vae.enable_slicing()

async def make_tts(text, voice, out_path):
    await edge_tts.Communicate(text, voice, pitch="+10Hz").save(out_path)

def generate_3d_cartoon(story_text, voice_choice, uploaded_song):
    lines = [l.strip() for l in story_text.strip().split("\n") if l.strip()]
    if not lines: return None
    v_map = {
        "English (Cute Kid - Ana)": "en-US-AnaNeural",
        "Hindi (Sweet - Swara)": "hi-IN-SwaraNeural",
        "Hindi (Male - Madhur)": "hi-IN-MadhurNeural",
        "Marathi (Sweet - Aarohi)": "mr-IN-AarohiNeural"
    }
    clips = []
    for idx, line in enumerate(lines):
        print(f"Rendering YouTube 16:9 Scene {idx+1}/{len(lines)}...")
        p3d = f"3D Pixar Disney animation style, ultra-realistic 3D render, {line}, vibrant cheerful colors, cute expressive characters, cinema lighting, 4k"
        out = pipe(
            prompt=p3d,
            negative_prompt="blurry, distorted, scary, dark, watermark, text, ugly",
            width=768,
            height=432,
            num_frames=24,
            guidance_scale=1.0,
            num_inference_steps=4,
            generator=torch.Generator(device).manual_seed(random.randint(1, 9999))
        )
        vp = f"scene_{idx}.mp4"
        export_to_video(out.frames[0], vp, fps=12)
        vc = VideoFileClip(vp)
        if voice_choice != "No Voice (Use My Song / Silent)":
            ap = f"aud_{idx}.mp3"
            asyncio.run(make_tts(line, v_map[voice_choice], ap))
            ac = AudioFileClip(ap)
            vc = concatenate_videoclips([vc] * (int(ac.duration // vc.duration) + 1)).subclip(0, ac.duration).set_audio(ac)
        else:
            vc = concatenate_videoclips([vc] * 5).subclip(0, 10)
        clips.append(vc)
    fv = concatenate_videoclips(clips, method="compose")
    if uploaded_song is not None:
        bgm = AudioFileClip(uploaded_song)
        fv = fv.set_audio(bgm.subclip(0, min(fv.duration, bgm.duration)))
    fout = "YouTube_3D_Kids_Ready.mp4"
    fv.write_videofile(fout, fps=24, codec="libx264", audio_codec="aac")
    print("ALL SCENES DONE!")
    return fout

with gr.Blocks(title="YouTube 3D Kids Cartoon Studio") as demo:
    gr.Markdown("# 🎬 YouTube 16:9 3D Realistic Kids Cartoon Studio (Free Cloud GPU)")
    with gr.Row():
        story_in = gr.Textbox(lines=5, label="Apni Rhyme ya Kahani likhein (Har line = 10 sec ka 16:9 3D Scene)", value="Cute baby lion dancing happily in a sunny jungle\nHappy Santa Claus waving near a glowing Christmas tree with snow")
        with gr.Column():
            voice_in = gr.Dropdown(["No Voice (Use My Song / Silent)", "English (Cute Kid - Ana)", "Hindi (Sweet - Swara)", "Marathi (Sweet - Aarohi)"], value="No Voice (Use My Song / Silent)", label="Audio / Silent Mode")
            song_in = gr.Audio(type="filepath", label="Apna Song / MP3 upload karein (Optional)")
            btn = gr.Button("⚡ 16:9 3D Video Banayein", variant="primary")
    vid_out = gr.Video(label="Taiyar YouTube 3D Video")
    btn.click(generate_3d_cartoon, inputs=[story_in, voice_in, song_in], outputs=vid_out)

demo.launch(share=True)
