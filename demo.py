"""Run a live visual demonstration or record a reproducible backup video."""
import argparse
from pathlib import Path
import numpy as np
from experiment import ROOT, setup, load_agent, environment, episode, write_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',type=Path,default=ROOT/'runs/seed_11/best_model.pth')
    p.add_argument('--seed',type=int,default=10_000_000)
    p.add_argument('--episodes',type=int,default=3)
    p.add_argument('--record',type=Path,help='MP4 output path; omit for a live window')
    args=p.parse_args()
    if args.episodes <= 0: raise ValueError('episodes must be positive')
    setup(0)
    agent,meta=load_agent(args.model)
    env=environment('rgb_array' if args.record else 'human')
    writer=None
    results=[]
    if args.record:
        import imageio.v2 as imageio
        from PIL import Image, ImageDraw, ImageFont
        args.record.parent.mkdir(parents=True,exist_ok=True)
        writer=imageio.get_writer(str(args.record),fps=50,codec='libx264',quality=8,macro_block_size=1)
    try:
        for i in range(args.episodes):
            seed=args.seed+i
            def frame_callback(frame,total,step):
                canvas=Image.new('RGB',(600,448),'#101d2d')
                canvas.paste(Image.fromarray(frame),(0,48))
                draw=ImageDraw.Draw(canvas)
                try:
                    font=ImageFont.truetype('arial.ttf',16)
                except OSError:
                    font=ImageFont.load_default()
                draw.text((12,5),f'DQN | training seed {meta.get("training_seed")} | demo seed {seed}',fill='white',font=font)
                draw.text((12,25),f'Episode {i+1}/{args.episodes}   Step {step}   Return {total:.1f}',fill='white',font=font)
                writer.append_data(np.asarray(canvas))
            result=episode(env,agent,seed,frame_callback=frame_callback if writer else None)
            results.append(result)
            print(result,flush=True)
            if writer:
                for _ in range(50):
                    frame_callback(env.render(),result['return'],result['length'])
        if writer:
            summary=Image.new('RGB',(600,448),'#101d2d')
            draw=ImageDraw.Draw(summary)
            try:
                heading_font=ImageFont.truetype('arial.ttf',24)
                body_font=ImageFont.truetype('arial.ttf',17)
            except OSError:
                heading_font=body_font=ImageFont.load_default()
            draw.text((24,32),'DQN visual demonstration',fill='white',font=heading_font)
            draw.text((24,80),'Yeszhanov Aliaskar and Altair Zhambl',fill='white',font=body_font)
            draw.text((24,118),'Greedy policy. No training during the demonstration.',fill='white',font=body_font)
            for index,result in enumerate(results):
                if index>=5: break
                draw.text((24,175+index*32),f'Seed {result["environment_seed"]}: return {result["return"]:.1f}, {result["outcome"]}',fill='white',font=body_font)
            draw.text((24,390),'See report.pdf for the full 3-run, 100-episode evaluation.',fill='white',font=body_font)
            for _ in range(100): writer.append_data(np.asarray(summary))
    finally:
        env.close()
        if writer: writer.close()
    if args.record:
        write_json(args.record.with_suffix('.json'),{'model':str(args.model.relative_to(ROOT)) if args.model.is_relative_to(ROOT) else str(args.model),
                   'selection':'explicit model argument and consecutive demo seeds; shipped backup uses preselected training seed 11',
                   'fps':50,'episodes':results})


if __name__=='__main__':
    main()
