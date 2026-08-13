"""
shap_explainer.py — SHAP GradientExplainer for image classification.
Dataset-independent. Compatible with SHAP 0.45+ (returns ndarray not list).
"""
import os, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf
from typing import List

try:
    import shap
    SHAP_AVAILABLE=True
except ImportError:
    SHAP_AVAILABLE=False

class SHAPExplainer:
    def __init__(self,model:tf.keras.Model,class_names:List[str],output_dir:str):
        if not SHAP_AVAILABLE: raise ImportError("pip install shap")
        self.model=model; self.class_names=class_names; self.output_dir=output_dir
        os.makedirs(output_dir,exist_ok=True)

    def explain(self,x_test:np.ndarray,y_pred:np.ndarray,
                n_samples:int=20,n_background:int=50):
        rng=np.random.default_rng(42)
        bg_idx=rng.choice(len(x_test),min(n_background,len(x_test)),replace=False)
        si=rng.choice(len(x_test),min(n_samples,len(x_test)),replace=False)
        background=x_test[bg_idx]; x_s=x_test[si]; p_s=y_pred[si]
        print(f"Computing SHAP values for {len(x_s)} images (background={len(background)}) ...")
        explainer=shap.GradientExplainer(self.model,background)
        raw=explainer.shap_values(x_s)
        # Normalise: SHAP 0.45+ → ndarray (N,H,W,C,K); older → list[K] of (N,H,W,C)
        sv=raw if isinstance(raw,np.ndarray) else np.stack(raw,axis=-1)
        print("SHAP values computed. Saving explanations ...")
        for i,(img,pc) in enumerate(zip(x_s,p_s)):
            self._save_single(img,sv[i,...,int(pc)],int(pc),int(si[i]),i)
        self._save_grid(x_s,sv,p_s,si)
        print(f"SHAP: {len(x_s)} explanations saved to {self.output_dir}")

    def _cname(self,idx): return self.class_names[idx] if idx<len(self.class_names) else str(idx)

    def _overlay(self,img,sv_map):
        agg=sv_map.sum(axis=-1)
        norm=(agg-agg.min())/(agg.max()-agg.min()+1e-8)
        rgb=plt.get_cmap("RdBu_r")(norm)[...,:3]        # (H,W,3)
        return np.clip(img*0.6+rgb*0.4,0,1).astype("float32")

    def _save_single(self,img,sv,pc,sample_idx,plot_idx):
        agg=sv.sum(axis=-1); vmax=np.abs(agg).max()+1e-8
        ov=self._overlay(img,sv); cn=self._cname(pc)
        fig,axes=plt.subplots(1,3,figsize=(9,3))
        axes[0].imshow(img);                                        axes[0].set_title("Original");         axes[0].axis("off")
        im=axes[1].imshow(agg,cmap="RdBu_r",vmin=-vmax,vmax=vmax); axes[1].set_title("SHAP Attribution"); axes[1].axis("off")
        plt.colorbar(im,ax=axes[1],shrink=0.8)
        axes[2].imshow(ov);                                         axes[2].set_title("Overlay");          axes[2].axis("off")
        fig.suptitle(f"SHAP — Predicted: {cn}",fontsize=9,fontweight="bold")
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir,f"shap_idx{sample_idx:05d}_{cn}.png"),dpi=120,bbox_inches="tight")
        plt.close()

    def _save_grid(self,x_s,sv,p_s,si):
        n=min(len(x_s),20); cols=5; rows=(n+cols-1)//cols
        fig,axes=plt.subplots(rows,cols,figsize=(cols*2.5,rows*2.5))
        axes=np.array(axes).reshape(-1)
        for i in range(n):
            pc=int(p_s[i]); ov=self._overlay(x_s[i],sv[i,...,pc])
            axes[i].imshow(ov); axes[i].set_title(self._cname(pc),fontsize=7); axes[i].axis("off")
        for j in range(n,len(axes)): axes[j].axis("off")
        fig.suptitle("SHAP Grid (red=supports class, blue=opposes class)",fontsize=10,fontweight="bold")
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir,"shap_summary_grid.png"),dpi=120,bbox_inches="tight")
        plt.close(); print("Saved SHAP grid: shap_summary_grid.png")