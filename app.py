import os, asyncio, random
import gradio as gr
import torch, edge_tts
from PIL import Image
from diffusers import AutoPipelineForText2Image, StableVideoDiffusionPipeline
from diffusers.utils import export_to_video
from moviepy.editor import VideoFileClip, AudioFileClip, concatenate_videoclips

device = "cuda" if torch.cuda.is_available() else "cpu"

# 1. क्रिस्टल-क्लियर 3D Pixar इमेज बनाने वाला मॉडल (SDXL-Turbo - सुपर फास्ट)
print("Loading 3D Image Generator...")
img_pipe = AutoPipelineForText2Image.from_pretrained(
    "stabilityai/sdxl-turbo", torch_dtype=torch.float16, variant="fp16"
).to(device)

# 2. उसी इमेज से असली 3D वीडियो बनाने वाला मॉडल (Image-to-Video)
print("Loading Image-to-3D-Video Engine...")
vid_pipe = StableVideoDiffusionPipeline.from_pretrained(
    "stabilityai/stable-video-diffusion-img2vid-xt", torch_dtype=torch.float16, variant="fp16"
).to(device)
vid_pipe.enable_model_cpu_offload()

async def make_tts(text, voice, out_path):
    await edge_tts.Communicate(text, voice, pitch="+10Hz").save(out_path)

def generate_scene_by_scene_video(story_text, voice_choice, scene_seconds, uploaded_song):
    lines = [l.strip() for l in story_text.strip().split("\n") if l.strip()]
    if not lines:
        return [], None

    v_map = {
        "English (Cute Kid - Ana)": "en-US-AnaNeural",
        "Hindi (Sweet - Swara)": "hi-IN-SwaraNeural",
        "Hindi (Male - Madhur)": "hi-IN-MadhurNeural",
        "Marathi (Sweet - Aarohi)": "mr-IN-AarohiNeural"
    }

    generated_images = []
    video_clips = []

    for idx, line in enumerate(lines):
        print(f"Step 1: Generating 3D Image for Scene {idx+1}/{len(lines)}...")
        prompt_3d = f"3D Pixar Disney animation movie scene, {line}, ultra-detailed 3D render, cute expressive characters, vibrant colors, cinematic lighting, 8k"
        
        # पहले हर सीन की 16:9 HD 3D इमेज बनाएं
        img = img_pipe(
            prompt=prompt_3d,
            width=768,
            height=432,
            num_inference_steps=4,
            guidance_scale=0.0,
            generator=torch.Generator(device).manual_seed(random.randint(1, 99999))
        ).images[0]
        
        img_path = f"scene_img_{idx}.png"
        img.save(img_path)
        generated_images.append((img_path, f"Scene {idx+1}: {line[:30]}..."))

        print(f"Step 2: Animating Scene {idx+1} Image into 3D Video...")
        # अब ठीक उसी इमेज से असली 3D मूविंग वीडियो बनाएं
        frames = vid_pipe(
            img,
            width=768,
            height=432,
            num_frames=25,
            decode_chunk_size=8,
            motion_bucket_id=140,
            noise_aug_strength=0.05,
            generator=torch.Generator(device).manual_seed(random.randint(1, 99999))
        ).frames[0]

        vp = f"scene_vid_{idx}.mp4"
        export_to_video(frames, vp, fps=8)
        vc = VideoFileClip(vp)

        if voice_choice != "No Voice (Use My Song / Silent)":
            ap = f"aud_{idx}.mp3"
            asyncio.run(make_tts(line, v_map[voice_choice], ap))
            ac = AudioFileClip(ap)
            loops = int(ac.duration // vc.duration) + 1
            vc = concatenate_videoclips([vc] * loops).subclip(0, ac.duration).set_audio(ac)
        else:
            loops = int(scene_seconds // vc.duration) + 1
            vc = concatenate_videoclips([vc] * loops).subclip(0, scene_seconds)

        video_clips.append(vc)

    final_vid = concatenate_videoclips(video_clips, method="compose")
    if uploaded_song is not None:
        bgm = AudioFileClip(uploaded_song)
        final_vid = final_vid.set_audio(bgm.subclip(0, min(final_vid.duration, bgm.duration)))

    fout = "Final_3D_Story_Movie.mp4"
    final_vid.write_videofile(fout, fps=24, codec="libx264", audio_codec="aac")
    print("ALL SCENES COMPLETED!")
    return generated_images, fout

with gr.Blocks(title="Pro Image-to-3D-Video Kids Studio") as demo:
    gr.Markdown("# 🎬 Pro Scene-by-Scene Image to 3D Video Studio (16:9 YouTube)")
    with gr.Row():
        story_in = gr.Textbox(lines=6, label="Apni Rhyme ya Kahani likhein (Har line = Alag 3D Image + Alag 3D Video)", value="Cute chubby Santa Claus ringing golden jingle bells near a glowing Christmas tree with snow\nCute baby reindeer and Santa Claus waving happily in a magical winter forest\nHappy Santa Claus flying in his red sleigh across a starry Christmas night sky")
        with gr.Column():
            voice_in = gr.Dropdown(["No Voice (Use My Song / Silent)", "English (Cute Kid - Ana)", "Hindi (Sweet - Swara)", "Marathi (Sweet - Aarohi)"], value="No Voice (Use My Song / Silent)", label="Audio / Silent Mode")
            dur_slider = gr.Slider(minimum=5, maximum=25, value=10, step=5, label="Har Scene ka Samay (Seconds)")
            song_in = gr.Audio(type="filepath", label="Apna Song / MP3 upload karein (Optional)")
            btn = gr.Button("⚡ Step 1 & 2: Pehle 3D Images aur Phir Video Banayein", variant="primary")
    
    gallery_out = gr.Gallery(label="Step 1: Har Scene ki Generated 3D Images", columns=3, height=240)
    vid_out = gr.Video(label="Step 2: Taiyar Scene-by-Scene 3D Video (Download karein)")
    
    btn.click(generate_scene_by_scene_video, inputs=[story_in, voice_in, dur_slider, song_in], outputs=[gallery_out, vid_out])

demo.launch(share=True)
