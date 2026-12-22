"""Build the report and offline slides from actual saved experiment outputs.

Requires requirements-artifacts.txt. No metric is entered manually.
"""
import csv
import html
import json
from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak
from reportlab.pdfgen import canvas
from experiment import ROOT, TRAIN_SEEDS

DOC=ROOT/'documents'
PROJECT=json.loads((ROOT/'project.json').read_text(encoding='utf-8'))
AUTHORS=' and '.join(PROJECT['authors'])
REFS=[
 ('Gymnasium Lunar Lander documentation','https://gymnasium.farama.org/environments/box2d/lunar_lander/'),
 ('Gymnasium handling time limits','https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/'),
 ('Mnih et al. Human level control through deep reinforcement learning 2015','https://doi.org/10.1038/nature14236'),
 ('Gymnasium implementation and heuristic controller','https://github.com/Farama-Foundation/Gymnasium/blob/v1.3.0/gymnasium/envs/box2d/lunar_lander.py')]


def load_csv(path):
    with Path(path).open(encoding='utf-8') as f: return list(csv.DictReader(f))


def build_report(agg, comp, training):
    final_check=json.loads((ROOT/'results/final_checkpoint_summary.json').read_text())
    styles=getSampleStyleSheet()
    styles.add(ParagraphStyle(name='Body',fontName='Helvetica',fontSize=10,leading=14,spaceAfter=8))
    styles.add(ParagraphStyle(name='SmallText',fontName='Helvetica',fontSize=8,leading=11,spaceAfter=5))
    styles.add(ParagraphStyle(name='ReportTitle',fontName='Helvetica-Bold',fontSize=25,leading=30,spaceAfter=14,textColor=colors.black))
    for n in ['Heading1','Heading2']:
        styles[n].textColor=colors.black
        styles[n].spaceAfter=9
    story=[]
    def p(text,style='Body'): story.append(Paragraph(text,styles[style]))
    def h(text): p(text,'Heading1')
    def table(rows,widths):
        data=[[Paragraph(str(x),styles['SmallText']) for x in row] for row in rows]
        t=Table(data,colWidths=widths,repeatRows=1,hAlign='LEFT')
        t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e7edf3')),
             ('GRID',(0,0),(-1,-1),.4,colors.HexColor('#d9d9d9')),
             ('VALIGN',(0,0),(-1,-1),'MIDDLE'),('LEFTPADDING',(0,0),(-1,-1),7),
             ('RIGHTPADDING',(0,0),(-1,-1),7),('TOPPADDING',(0,0),(-1,-1),6),
             ('BOTTOMPADDING',(0,0),(-1,-1),6)]))
        story.extend([t,Spacer(1,10)])
    def fig(name,caption,height=220):
        image=Image(str(ROOT/'figures'/name),width=495,height=height,kind='proportional')
        story.append(image); p(caption,'SmallText')
    p('Deep Q Learning for<br/>LunarLander v3','ReportTitle')
    p(f'{AUTHORS}<br/>RL26 Endterm Project and Final Presentation','Body')
    p('Three independent training runs and a held-out comparison with heuristic and random policies.','Body')
    h('Research question and main result')
    p('The task is to land a lunar module near the designated pad without crashing, while limiting engine use. Can a DQN agent learn useful control from eight observations and four discrete actions, and how does it compare with a hand-designed landing controller? RL fits this task because engine decisions affect future motion and landing outcomes, while training uses interaction rewards rather than labelled optimal actions.')
    p(f'The three selected DQN policies achieved a mean test return of <b>{agg["mean_return_across_runs"]:.2f} +/- {agg["std_of_run_mean_returns"]:.2f}</b>. The variability here is the sample standard deviation of the three run means, each estimated on the same 100 held-out environment seeds. The heuristic achieved {float(comp[3]["mean_return"]):.2f} and the random policy achieved {float(comp[4]["mean_return"]):.2f}.')
    delta=agg['mean_return_across_runs']-float(comp[3]['mean_return'])
    p(f'DQN scored {abs(delta):.2f} points {"above" if delta>=0 else "below"} the heuristic on this fixed test set. This is a descriptive comparison. Three training seeds and a single test set do not establish statistical superiority or robustness under different physics.')
    table([['Design element','Protocol'],['Independent training seeds','11, 22, 33'],['Training budget','1500 episodes per run, maximum 1000 steps per episode'],['Checkpoint selection','20 separate validation episodes every 100 training episodes'],['Final evaluation','100 held-out episodes per policy with exploration disabled'],['Primary variability','Sample SD of the three DQN run mean returns']],[145,350])
    p('All reported values come from runs/ and results/. The original project checkpoint is not included in the new experimental results.','SmallText')
    story.append(PageBreak())
    h('Problem formulation')
    p('The environment is Gymnasium LunarLander-v3 with discrete actions and default physics: gravity -10, wind disabled and a 1000-step TimeLimit. The physical simulator supplies transitions, so the agent does not learn or use an explicit dynamics model. Terrain generation, initial force and engine dispersion introduce variability. [1, 4]')
    table([['MDP component','Definition'],['Observation','Normalized horizontal and vertical position, horizontal and vertical velocity, angle, angular velocity and two binary leg-contact indicators.'],['Actions','0: no engine; 1: left orientation engine; 2: main engine; 3: right orientation engine.'],['Transition','The chosen engine applies force or torque, then Box2D advances the physical system. A new observation and reward follow.'],['Objective','Maximize expected discounted return during learning, with gamma = 0.99. Evaluation reports the undiscounted episode return.']],[108,387])
    p('Reward uses the change in a shaping potential:','Body')
    p('Phi(s) = -100 sqrt(x^2 + y^2) -100 sqrt(vx^2 + vy^2)<br/>-100 abs(angle) +10 left_contact +10 right_contact','SmallText')
    p('For nonterminal transitions, reward is the change in Phi, minus 0.30 for main-engine power and 0.03 for side-engine power. The terminal reward is set to -100 on a crash or horizontal exit, or +100 when the body settles and sleeps. These terminal values replace the ordinary step reward in the implementation. [4]')
    p('True termination occurs on hull contact with terrain, horizontal exit from the viewport or a sleeping lander. The TimeLimit separately truncates an episode after 1000 steps. The replay mask stores only true termination, so the value target retains its future-value term at a time limit. [2, 4]')
    p('The report distinguishes return >= 200 from a physical outcome. The first is a reward threshold. The auxiliary settled metric detects a sleeping body without a recorded crash or exit; it does not guarantee landing between the flags. [1, 4]')
    story.append(PageBreak())
    h('Algorithm and experimental setup')
    p('The agent implements vanilla DQN in PyTorch. A fully connected network maps 8 inputs through two 128-unit ReLU layers to 4 action values. Replay sampling breaks up consecutive experience, and a separate target network reduces rapid changes in the learning target. [3]')
    p('<b>Target:</b> y = r + gamma (1 - terminated) max Q_target(s_next, a)<br/><b>Loss:</b> mean Huber loss between Q_policy(s, action) and y.<br/><b>Control:</b> epsilon-greedy during training, argmax Q during validation and test.')
    table([['Parameter','Value'],['Optimizer and learning rate','Adam, 0.001'],['Discount and batch size','0.99 and 64'],['Replay capacity','100000 transitions, uniform sampling without replacement'],['Exploration','epsilon starts at 1.0; multiply by 0.995 after each episode; floor 0.01'],['Target update','Hard copy every 1000 optimization steps'],['Learning frequency','One update per environment step after 64 transitions'],['Gradient clipping','Maximum global norm 10'],['Execution','CPU, one PyTorch thread per run, deterministic algorithms']],[145,350])
    p('Training seeds control Python, NumPy, neural-network initialization, exploration and replay sampling. Run s uses environment seeds s*100000 + episode. Validation uses 8000000-8000019 and test uses 9000000-9000099. The sets are disjoint. A checkpoint is selected by the highest validation mean, with the earlier checkpoint winning a tie. Final test results do not select checkpoints or tune hyperparameters.')
    p('The meaningful baseline is Gymnasium\'s supplied heuristic controller. It computes angle and hover corrections from position and velocity, then selects an engine using fixed thresholds. It uses domain knowledge and no training. A uniform random policy provides an additional lower reference. Both use exactly the same 100 test seeds and time limit as DQN. [4]')
    p('Budget is fixed in episodes, not transitions; episode lengths and therefore transition counts differ. Full settings, source hashes, dependency versions and per-run elapsed time are stored alongside every run.','SmallText')
    story.append(PageBreak())
    h('Learning behaviour')
    fig('learning_curves.png','Figure 1. Rolling 100-episode training means. The shaded band is one sample SD across three independent runs, not a confidence interval.',245)
    fig('validation_curves.png','Figure 2. Greedy validation results at 100-episode intervals. The maximum within each run determines its submitted best_model.pth.',230)
    p('Training curves include exploratory actions. They must not be interpreted as the final greedy-policy evaluation. Validation can fluctuate even when a smoothed training curve improves.','SmallText')
    p('The last 100 training episodes averaged '+', '.join(f'{t["last100_training_mean"]:.2f} for seed {s}' for s,t in zip(TRAIN_SEEDS,training))+'. Validation selected episodes '+', '.join(f'{t["best_episode"]} for seed {s}' for s,t in zip(TRAIN_SEEDS,training))+'.','SmallText')
    story.append(PageBreak())
    h('Held-out results')
    rows=[['Policy','Mean return','Episode SD','Return >= 200','Settled']]
    for r in comp:
        label=f'DQN seed {r["training_seed"]}' if r['method']=='DQN' else r['method'].capitalize()
        rows.append([label,f'{float(r["mean_return"]):.2f}',f'{float(r["std_return_across_episodes"]):.2f}',f'{float(r["return_ge_200_percent"]):.0f}%',f'{float(r["settled_percent"]):.0f}%'])
    table(rows,[120,92,92,99,92])
    p(f'<b>Across independent DQN trainings:</b> mean return {agg["mean_return_across_runs"]:.2f} +/- {agg["std_of_run_mean_returns"]:.2f}; mean threshold rate {agg["mean_return_ge_200_percent"]:.2f}% +/- {agg["std_return_ge_200_percent"]:.2f} percentage points. Both +/- quantities are sample SD across three runs. Table episode SD describes a different source of variability, within one policy.')
    fig('test_comparison.png','Figure 3. Mean return on the same 100 test seeds for every policy. Individual DQN runs are shown instead of hiding them in one aggregate.',210)
    table([['Run','Selected episode','Training transitions','Elapsed minutes']]+[
        [str(s),str(t['best_episode']),str(t['environment_steps']),f'{t["elapsed_seconds"]/60:.1f}'] for s,t in zip(TRAIN_SEEDS,training)],[70,125,160,140])
    p('Elapsed times include periodic validation and reflect concurrent execution on this machine. They are not a controlled speed benchmark. Raw per-episode test rewards and termination outcomes are saved for all five policies.','SmallText')
    story.append(PageBreak())
    h('Limitations and improvements')
    p(f'A secondary check of the final checkpoints produced a mean test return of {final_check["mean_final_return"]:.2f} +/- {final_check["std_of_final_run_means"]:.2f} across the three runs. It used the same test set after training and did not affect model selection. The main results refer to the specified validation-selection rule, not to every checkpoint during learning. The per-seed comparison is saved separately.')
    p('Three training seeds meet the minimum requirement but provide an uncertain estimate of run-to-run variability. The fixed test set measures performance under default physics only. A useful next study would add two training seeds, multiple held-out evaluation sets and stress tests with wind or altered gravity.')
    p('Validation selection can overfit its 20 scenarios. A larger validation set and an explicitly reserved robustness set would strengthen generalization checks. The secondary final-checkpoint comparison helps expose selection sensitivity. Episode-based budgets also allow different numbers of updates; a fixed transition budget would improve computational comparability.')
    p('Vanilla DQN can overestimate action values. Double DQN, a lower learning rate or prioritized replay are possible improvements, but none was evaluated here. The hand-designed heuristic is a strong practical comparator, not an algorithm with matched training cost. No claim is made about optimality or superiority to modern policy-gradient methods.')
    h('Reproducibility and demonstration')
    p('README.md gives installation, evaluation and full rerun commands. Each run contains its configuration, incremental training history, validation history, selected and final weights, test episodes and summaries. Reproducing training uses fresh output directories. CPU execution and pinned packages reduce variation, although different hardware or library builds may still change floating-point trajectories.')
    p('The live demonstration uses demo.py. The backup MP4 records the model from preselected training seed 11 on three consecutive demo seeds beginning at 10000000. These seeds are separate from training, validation and test. The recording does not select episodes based on successful outcomes.')
    h('Contributions')
    p(f'<b>{AUTHORS}.</b> '+PROJECT['contribution'])
    p('Project provenance: this package extends the supplied LunarLander-v3 code. AI assistance supported code review, experiment automation and preparation of the submission materials. The authors should verify the submitted explanation and be ready to explain every component individually.','SmallText')
    h('References')
    for i,(title,url) in enumerate(REFS,1):
        p(f'[{i}] {title}. <link href="{url}" color="#245b86">{url}</link>','SmallText')
    def footer(c,doc):
        c.setFont('Helvetica',8); c.setFillColor(colors.HexColor('#555555'))
        c.drawString(48,28,'RL26  |  LunarLander v3 DQN')
        c.drawRightString(A4[0]-48,28,str(doc.page))
    SimpleDocTemplate(str(DOC/'report.pdf'),pagesize=A4,rightMargin=48,leftMargin=48,topMargin=42,bottomMargin=43).build(story,onFirstPage=footer,onLaterPages=footer)


def slide_contents(agg,comp):
    return [
      {'title':'Deep Q Learning for LunarLander v3','body':[AUTHORS,'RL26 Endterm and Final','Three independent runs and two baselines'],'notes':'Introduce both authors. State the research question and the scope of the experiment.'},
      {'title':'The control problem','body':['Eight observations describe position, velocity, angle and leg contact.','Four actions switch the engines.','Engine decisions affect later landing outcomes, which makes sequential reward-based learning appropriate.'],'notes':'Explain why a labelled correct action is not required. Describe the simulator as the source of transitions. Reference: '+REFS[0][1]},
      {'title':'Rewards and episode endings','body':['Reward encourages progress toward a stable landing and penalizes engine use.','Crashes and exits terminate the episode. A settled body also terminates it.','A 1000-step time limit truncates the rollout. DQN still bootstraps at this limit.'],'notes':'Describe shaping, the terminal reward override and the distinction between terminated and truncated. References: '+REFS[1][1]+' and '+REFS[3][1]},
      {'title':'The DQN update','body':['Network: 8 inputs, two 128-unit ReLU layers, 4 action values.','Uniform replay buffer with 100000 transitions and batches of 64.','Target: r + 0.99 (1 - terminated) max Q_target(s_next, a).','Adam with Huber loss. Target weights copied every 1000 updates.'],'notes':'Explain off-policy learning, epsilon-greedy exploration and why the target network is separate. Reference: '+REFS[2][1]},
      {'title':'Independent experiments','body':['Training seeds 11, 22 and 33. Each run starts from new weights.','1500 training episodes per run. Same hyperparameters.','20 validation scenarios select a checkpoint every 100 episodes.','100 separate test scenarios evaluate each policy.'],'notes':'Emphasize that changing evaluation seeds for one model is not independent training. Show disjoint seed ranges if asked.'},
      {'title':'Baseline comparison','body':['Heuristic: fixed feedback rules based on position and velocity. No learning.','Random: uniformly choose among four actions.','Both use the same observations, test seeds and 1000-step limit as DQN.'],'notes':'The heuristic contains domain knowledge and is therefore a meaningful comparator. It is imported from Gymnasium, not claimed as original work. Reference: '+REFS[3][1]},
      {'title':'Learning across three seeds','image':'learning_curves.png','body':['Rolling 100-episode means. Shading shows one SD across runs.'],'notes':'Describe the actual shape of the curves. Training includes exploration and is distinct from final test performance.'},
      {'title':'Held-out test results','image':'test_comparison.png','body':[f'DQN mean across runs: {agg["mean_return_across_runs"]:.2f} +/- {agg["std_of_run_mean_returns"]:.2f}.','The SD above is across three run means, not across 300 episodes.'],'notes':'Each bar uses 100 common test seeds. Explain whether DQN beat the heuristic and avoid claiming statistical significance.'},
      {'title':'Variability and limitations','image':'test_distributions.png','body':['Three training seeds. Default physics only.','A 20-scenario validation set may influence checkpoint selection.'],'notes':'Explain within-policy episode variability versus between-run variability. Suggest more seeds, a larger validation set and wind stress tests.'},
      {'title':'Live demonstration','body':['Run: python demo.py --episodes 3','The default model is from training seed 11.','Demo seeds are separate from all experimental sets.','Backup recording: demo/backup_demo.mp4'],'notes':'Open the live window and describe engines, observation and reward. If the window fails, play the MP4. Do not present this short demonstration as statistical evidence.'},
      {'title':'Contributions and next steps','body':[AUTHORS,'Both authors contributed equally to all project development parts.','Next experiments: five seeds, physics stress tests and Double DQN.','Code, weights, raw results and rerun commands accompany the report.'],'notes':'Both authors must answer individual questions. Explain which files reproduce the results and distinguish implemented work from proposed improvements.'}
    ]


def build_slides(agg,comp):
    slides=slide_contents(agg,comp)
    training=[json.loads((ROOT/'runs'/f'seed_{s}'/'training_summary.json').read_text()) for s in TRAIN_SEEDS]
    final_check=json.loads((ROOT/'results/final_checkpoint_summary.json').read_text())
    slides[6]['notes']+=' Final rolling-100 training means: '+', '.join(f'seed {s}: {t["last100_training_mean"]:.2f}' for s,t in zip(TRAIN_SEEDS,training))+'. Validation-selected episodes: '+', '.join(f'seed {s}: {t["best_episode"]}' for s,t in zip(TRAIN_SEEDS,training))+'.'
    slides[7]['notes']+=f' Measured DQN aggregate: {agg["mean_return_across_runs"]:.2f} +/- {agg["std_of_run_mean_returns"]:.2f}. Heuristic: {float(comp[3]["mean_return"]):.2f}. Random: {float(comp[4]["mean_return"]):.2f}.'
    slides[8]['notes']+=f' Secondary final-checkpoint result: {final_check["mean_final_return"]:.2f} +/- {final_check["std_of_final_run_means"]:.2f}. Compare with the validation-selected policies; this diagnostic did not change checkpoint selection.'
    (DOC/'slides_source.json').write_text(json.dumps(slides,indent=2),encoding='utf-8')
    c=canvas.Canvas(str(DOC/'presentation.pdf'),pagesize=(960,540))
    c.setTitle('Deep Q Learning for LunarLander v3')
    c.setAuthor(AUTHORS)
    for i,s in enumerate(slides):
        title_style=ParagraphStyle('title',fontName='Helvetica-Bold',fontSize=40 if i==0 else 32,leading=46 if i==0 else 38,textColor=colors.HexColor('#132b40'))
        title=Paragraph(html.escape(s['title']),title_style)
        _,th=title.wrap(850,130); title.drawOn(c,55,490-th)
        if 'image' in s:
            c.drawImage(str(ROOT/'figures'/s['image']),125,132,width=710,height=310,preserveAspectRatio=True,anchor='c')
            y=102
            size,leading=17,22
        else:
            y=350 if i==0 else 380
            size,leading=23,31
        for text in s['body']:
            p=Paragraph(html.escape(text),ParagraphStyle('body',fontName='Helvetica',fontSize=size,leading=leading,textColor=colors.HexColor('#223746')))
            _,h=p.wrap(840,180)
            p.drawOn(c,60,y-h); y-=h+(20 if 'image' not in s else 5)
        c.setFont('Helvetica',10); c.setFillColor(colors.HexColor('#667788'))
        c.drawString(60,23,'RL26  /  LunarLander v3')
        c.drawRightString(900,23,f'{i+1} / {len(slides)}')
        c.showPage()
    c.save()
    sections=[]
    for i,s in enumerate(slides):
        image=f'<img src="../figures/{s["image"]}" alt="{html.escape(s["title"])}">' if 'image' in s else ''
        body=''.join('<p>'+html.escape(x)+'</p>' for x in s['body'])
        sections.append(f'<section class="slide" id="slide-{i+1}"><h1>{html.escape(s["title"])}</h1>{image}<div class="body">{body}</div><footer>{i+1} / {len(slides)}</footer><aside>{html.escape(s["notes"])}</aside></section>')
    doc='''<!doctype html><html lang="en"><meta charset="utf-8"><title>LunarLander v3 final presentation</title><style>
    *{box-sizing:border-box}body{margin:0;background:#e5eaf0;color:#132b40;font-family:Arial,sans-serif}.slide{background:white;width:960px;height:540px;padding:44px 55px;margin:24px auto;position:relative;page-break-after:always;overflow:hidden}.slide h1{font-size:36px;line-height:1.15;margin:0 0 36px}.body p{font-size:24px;line-height:1.3;margin:0 0 22px}.slide:has(img) h1{margin-bottom:5px}.slide img{display:block;max-width:720px;height:322px;object-fit:contain;margin:0 auto}.slide:has(img) .body p{font-size:17px;line-height:1.25;margin:4px 0}.slide footer{position:absolute;bottom:18px;right:50px;font-size:12px;color:#667788}aside{display:none}body.show-notes aside{display:block;position:absolute;bottom:45px;left:55px;right:55px;background:#f2f4f6;padding:10px;font-size:15px}body.present .slide{display:none;margin:0 auto}body.present .slide.active{display:block;position:absolute;left:50%;top:50%;transform:translate(-50%,-50%) scale(var(--scale,1));transform-origin:center}body.present{background:#111;overflow:hidden}body.present .help{display:none}.help{padding:12px;text-align:center;font-size:14px}@media print{.help{display:none}.slide{margin:0;break-after:page}body{background:white}@page{size:960px 540px;margin:0}}
    </style><div class="help">P: presentation mode. Arrow keys: next/previous slide. N: speaker notes. F11: full screen.</div>'''+''.join(sections)+'''<script>function fit(){document.documentElement.style.setProperty('--scale',Math.min(innerWidth/960,innerHeight/540))}addEventListener('resize',fit);fit();let current=0;const slides=[...document.querySelectorAll('.slide')];function show(){slides.forEach((s,i)=>s.classList.toggle('active',i===current))}show();document.addEventListener('keydown',e=>{if(e.key.toLowerCase()==='p')document.body.classList.toggle('present');if(e.key.toLowerCase()==='n')document.body.classList.toggle('show-notes');if(['ArrowRight','PageDown',' '].includes(e.key)){current=Math.min(slides.length-1,current+1);show();e.preventDefault()}if(['ArrowLeft','PageUp'].includes(e.key)){current=Math.max(0,current-1);show();e.preventDefault()}});</script></html>'''
    (DOC/'presentation.html').write_text(doc,encoding='utf-8')
    (DOC/'speaker_notes.txt').write_text('\n\n'.join(f'{i+1}. {s["title"]}\n{s["notes"]}' for i,s in enumerate(slides)),encoding='utf-8')


def main():
    DOC.mkdir(exist_ok=True)
    agg=json.loads((ROOT/'results/aggregate.json').read_text())
    comp=load_csv(ROOT/'results/comparison.csv')
    training=[json.loads((ROOT/'runs'/f'seed_{s}'/'training_summary.json').read_text()) for s in TRAIN_SEEDS]
    build_report(agg,comp,training)
    build_slides(agg,comp)
    print('Built report.pdf, presentation.pdf, editable HTML and slide sources.')


if __name__=='__main__':
    main()
