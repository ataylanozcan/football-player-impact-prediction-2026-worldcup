"""Generate thesis figures from saved metrics and simulation outputs."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay
OUT=Path('output'); OUT.mkdir(exist_ok=True)

def plot_cm(m,path):
    disp=ConfusionMatrixDisplay(np.array(m['confusion_matrix']),display_labels=['Away','Draw','Home']); disp.plot(values_format='d'); plt.title('Chronological holdout confusion matrix'); plt.tight_layout(); plt.savefig(path,dpi=200); plt.close()

def plot_models(metrics,path):
    rows=[{'model':k,'accuracy':v.get('accuracy',np.nan),'macro_f1':v.get('macro_f1',np.nan),'balanced_accuracy':v.get('balanced_accuracy',np.nan)} for k,v in metrics.get('models',{}).items()]
    if not rows: return
    df=pd.DataFrame(rows).sort_values('macro_f1'); ax=df.plot.barh(x='model',y=['accuracy','macro_f1','balanced_accuracy'],figsize=(9,5)); ax.set_xlim(0,1); ax.set_xlabel('Score'); ax.set_ylabel(''); ax.set_title('Model comparison'); plt.tight_layout(); plt.savefig(path,dpi=200); plt.close()

def plot_champs(sim,path,top=12):
    probs=sim.get('probabilities',{}).get('champion',{})
    if not probs: return
    df=pd.DataFrame(probs.items(),columns=['team','prob']).sort_values('prob',ascending=False).head(top); ax=df.sort_values('prob').plot.barh(x='team',y='prob',legend=False,figsize=(8,6)); ax.set_xlabel('Champion probability'); ax.set_ylabel(''); ax.set_title('2026 World Cup simulation'); plt.tight_layout(); plt.savefig(path,dpi=200); plt.close()

def main():
    p=argparse.ArgumentParser(); p.add_argument('--metrics',default='output/model_metrics.json'); p.add_argument('--simulation',default='output/worldcup_2026_simulation_baseline.json'); args=p.parse_args()
    if Path(args.metrics).exists():
        metrics=json.loads(Path(args.metrics).read_text()); selected=metrics.get('selected_model','soft_voting_ensemble'); m=metrics.get('models',{}).get(selected)
        if m: plot_cm(m,OUT/'confusion_matrix.png')
        plot_models(metrics,OUT/'model_comparison.png')
    if Path(args.simulation).exists(): plot_champs(json.loads(Path(args.simulation).read_text()),OUT/'win_probabilities.png')
    print('Visual outputs saved in output/.')
if __name__=='__main__': main()
