import os, re, asyncio, random
import gradio as gr
import torch
import edge_tts
from diffusers import DiffusionPipeline, AnimateDiffPipeline, MotionAdapter, EulerDiscreteScheduler
from diffusers.utils import export_to_video
from moviepy.editor import VideoFileClip, AudioFileClip, concatenate_videoclips

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Running on Cloud Device: {device}")

# 1. फ्री ओपन-सोर्स 3D एनीमेशन मॉडल लोड करें (Google Colab T4 GPU पर)
adapter = MotionAdapter.from_pretrained("guoyww/animatediff-motion-adapter-v1-5-2", torch_dtype=torch.float16)
pipe = AnimateDiffPipeline.from_pretrained("emilianJR/epiCRealism", motion_adapter=adapter, torch_dtype=torch.float16).to(device)
pipe.scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config, timestep_spacing="trailing", beta_schedule="linear")
pipe.enable_vae_slicing()

async def make_tts(text, voice, out_path):
    await edge_tts.Communicate(text, voice, pitch="+10Hz").save(out_path)

def generate_3d_cartoon(story_text, voice_choice, uploaded_song):
    lines = [l.strip() for l in story_text.strip().split("\n") if l.strip()]
    if not lines:
        return None
    
    voice_map = {
        "English (Cute Kid - Ana)": "en-US-AnaNeural",
        "Hindi (Sweet - Swara)": "hi-IN-SwaraNeural",
        "Hindi (Male - Madhur)": "hi-IN-MadhurNeural",
        "Marathi (Sweet - Aarohi)": "mr-IN-AarohiNeural"
    }

    clips = []
    for idx, line in enumerate(lines):
        # 3D Pixar / Disney स्टाइल प्रॉम्प्ट
        prompt_3d = f"3D Pixar Disney animation style, ultra-realistic 3D render, {line}, vibrant cheerful colors, cute expressive characters, cinema lighting, 4k"
        neg_prompt = "blurry, distorted, scary, dark, watermark, text, ugly, bad anatomy"
        
        # असली 3D मूविंग वीडियो क्लिप जनरेट करें
        output = pipe(
            prompt=prompt_3d,
            negative_prompt=neg_prompt,
            num_frames=24,
            guidance_scale=7.5,
            num_inference_steps=20,
            generator=torch.Generator(device).manual_seed(random.randint(1, 9999))
        )
        vid_path = f"scene_{idx}.mp4"
        export_to_video(output.frames[0], vid_path, fps=8)
        v_clip = VideoFileClip(vid_path)

        if voice_choice != "No Voice (Use My Song / Silent)":
            aud_path = f"aud_{idx}.mp3"
            asyncio.run(make_tts(line, voice_map[voice_choice], aud_path))
            a_clip = AudioFileClip(aud_path)
            # ऑडियो की लंबाई के हिसाब से वीडियो को लूप करें
            loops = int(a_clip.duration // v_clip.duration) + 1
            v_clip = concatenate_videoclips([v_clip] * loops).subclip(0, a_clip.duration).set_audio(a_clip)
        else:
            # बिना आवाज़ के हर सीन को 8-10 सेकंड का बनाएं
            v_clip = concatenate_videoclips([v_clip] * 3)

        clips.append(v_clip)

    final_vid = concatenate_videoclips(clips, method="compose")
    if uploaded_song is not None:
        bgm = AudioFileClip(uploaded_song)
        final_vid = final_vid.set_audio(bgm.subclip(0, min(final_vid.duration, bgm.duration)))

    final_out = "3D_Kids_Cartoon_Ready.mp4"
    final_vid.write_videofile(final_out, fps=24, codec="libx264", audio_codec="aac")
    return final_out

with gr.Blocks(title="Cloud 3D Kids Cartoon Studio") as demo:
    gr.Markdown("# 🎬 3D Realistic Kids Cartoon & Rhyme Studio (Free Cloud GPU)")
    with gr.Row():
        story_in = gr.Textbox(lines=6, label="अपनी राइम या कहानी लिखें (हर नई लाइन = नया 3D सीन)", value="Cute baby lion dancing happily in a sunny jungle\nHappy Santa Claus waving near a glowing Christmas tree with snow")
        with gr.Column():
            voice_in = gr.Dropdown(["No Voice (Use My Song / Silent)", "English (Cute Kid - Ana)", "Hindi (Sweet - Swara)", "Marathi (Sweet - Aarohi)"], value="No Voice (Use My Song / Silent)", label="आवाज़ या साइलेंट मोड")
            song_in = gr.Audio(type="filepath", label="अपना गाना / Song अपलोड करें (Optional)")
            btn = gr.Button("⚡ 3D Realistic वीडियो बनाएं", variant="primary")
    vid_out = gr.Video(label="आपका तैयार 3D कार्टून वीडियो (यहाँ से डाउनलोड करें)")
    btn.click(generate_3d_cartoon, inputs=[story_in, voice_in, song_in], outputs=vid_out)

demo.launch(share=True)
