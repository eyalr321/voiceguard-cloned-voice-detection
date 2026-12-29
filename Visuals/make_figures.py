import csv, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'text.color':'#14233B','axes.labelcolor':'#14233B','xtick.color':'#14233B','ytick.color':'#4A5A73'})
COL={'S0':'#8A97A8','C1':'#0B7377','X1':'#5A40C4','A1':'#D9793F'}
NAME={'S0':'S0 shortcut check (control)','C1':'C1 CNN on log-mel','X1':'X1 XLS-R fine-tuned','A1':'A1 AASIST zero-shot'}
def bars(rows,tests,labels,title,out,note):
    ms=[m for m in COL if any(r[0]==m for r in rows)]; w=.8/len(ms)
    f,a=plt.subplots(figsize=(11,5.6),dpi=160)
    for i,m in enumerate(ms):
        for j,t in enumerate(tests):
            e,lo,hi=next(r[2:] for r in rows if r[0]==m and r[1]==t); x=j+(i-(len(ms)-1)/2)*w
            a.bar(x,e,w*.9,color=COL[m],label=NAME[m] if j==0 else None,zorder=2)
            a.errorbar(x,e,yerr=[[max(e-lo,0)],[max(hi-e,0)]],color='#14233B',lw=1.1,capsize=3,zorder=3)
            a.text(x,hi+.012,f'{e:.3f}',ha='center',fontsize=10)
    a.axhline(.1,color='#B93A2D',ls='--',lw=1.4,zorder=1); a.text(-.8,.107,'target 0.10',color='#14233B',fontsize=10)
    a.axhline(.5,color='#4A5A73',ls=':',lw=1.2,zorder=1); a.text(-.8,.507,'chance 0.50',fontsize=10,color='#4A5A73')
    a.set_xticks(range(len(tests)),labels); a.set_xlim(-.82,len(tests)-.42); a.set_ylim(0,.76); a.set_ylabel('EER (lower is better)')
    for s in('top','right','left'): a.spines[s].set_visible(False)
    a.grid(axis='y',color='#E3E8EF',lw=.8,zorder=0); a.set_axisbelow(True); a.tick_params(length=0)
    a.legend(loc='upper center',bbox_to_anchor=(.5,-.09),ncol=len(ms),frameon=False,fontsize=11); a.set_title(title,loc='left',fontweight='bold',fontsize=14,pad=12)
    f.text(.01,.005,note,fontsize=9,color='#4A5A73'); f.tight_layout(rect=(0,.035,1,1)); f.savefig(out); plt.close(f)
import os; os.chdir(os.path.dirname(os.path.abspath(__file__))); R='../Results/'
k={'S0_shortcut':'S0','C1_cnn_logmel':'C1','A1_aasist_zeroshot':'A1'}
r2=[(k[r['model']],r['test_set'],float(r['eer']),float(r['eer_ci_low']),float(r['eer_ci_high'])) for r in csv.DictReader(open(R+'audio_stage2_results.csv'))]
bars(r2,['en_clean','en_phone','he_clean','he_phone'],['English clean','English phone','Hebrew clean','Hebrew phone'],'Round 1: detection error rises on the phone and in Hebrew','stage2_eer.png','Whiskers: 95% bootstrap CI over clips. English test 31 real + 29 cloned; Hebrew 126 + 116.')
r3=[(r['model'][:2],r['test'],float(r['EER']),float(r['ci_low']),float(r['ci_high'])) for r in csv.DictReader(open(R+'audio_stage3_results.csv'))]
bars(r3,['ITW clean','ITW phone','HE kNN-VC clean','HE kNN-VC phone'],['In-the-Wild clean','In-the-Wild phone','Hebrew clean','Hebrew phone'],'Round 2: XLS-R halves the CNN error on clean English only','stage3_eer.png','Whiskers: 95% bootstrap CI over clips. In-the-Wild test 354 real + 337 fake; Hebrew 126 + 116.')

# Confusion matrices of the three-way call type (verification + detector), rows = truth
cm = list(csv.DictReader(open(R + 'audio_stage4_confusion.csv'))); names = ['real', 'impostor', 'clone']
f, axes = plt.subplots(1, 4, figsize=(13, 4), dpi=160)
for a, t, title in zip(axes, ['EN clean', 'EN phone', 'HE clean', 'HE phone'], ['English clean', 'English phone', 'Hebrew clean', 'Hebrew phone']):
    n = [[int(r['pred_' + p]) for p in names] for r in cm if r['test'] == t]; share = [[v / sum(row) for v in row] for row in n]
    a.imshow(share, cmap='Blues', vmin=0, vmax=1)
    for i in range(3):
        for j in range(3): a.text(j, i, f'{n[i][j]}\n{share[i][j]:.0%}', ha='center', va='center', fontsize=11, color='white' if share[i][j] > .55 else '#14233B')
    a.set_xticks(range(3), names); a.set_yticks(range(3), names if a is axes[0] else [''] * 3); a.tick_params(length=0); a.set_title(title, fontsize=12, fontweight='bold'); a.set_xlabel('predicted')
    for s in a.spines.values(): s.set_visible(False)
axes[0].set_ylabel('true call type'); f.suptitle('Clones are often taken for the real supplier', x=.01, ha='left', fontweight='bold', fontsize=14)
f.tight_layout(); f.savefig('call_type_confusion.png'); plt.close(f)
