from pathlib import Path
import json
import io
import base64
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
from flask import Flask, render_template, request, redirect, url_for, flash, send_from_directory

from model_core import (
    N_NODES, FEATURES, graph, make_scenario, load_scenarios_from_csv,
    train_gcn, save_bundle, load_bundle, predict, graph_distance,
    evaluate_noise_curve, generate_dataset_csv
)

BASE=Path(__file__).resolve().parent
DATA=BASE/'data'; MODELS=BASE/'models'; PLOTS=BASE/'static'/'plots'
DATA.mkdir(exist_ok=True); MODELS.mkdir(exist_ok=True); PLOTS.mkdir(parents=True,exist_ok=True)
DEFAULT_DATA=DATA/'synthetic_power_fault_training.csv'
ACTIVE_DATA=DATA/'active_training.csv'
BUNDLE=MODELS/'gnn_fault_bundle.pt'
META=MODELS/'metrics.json'
CURVE=MODELS/'noise_curve.json'

app=Flask(__name__); app.secret_key='gnn-fault-noisy-demo'
app.config['MAX_CONTENT_LENGTH']=250*1024*1024

def load_metrics():
    if META.exists():
        try:return json.loads(META.read_text())
        except:return None
    return None

def active_path(): return ACTIVE_DATA if ACTIVE_DATA.exists() else DEFAULT_DATA

def ensure_default_data():
    if not DEFAULT_DATA.exists(): generate_dataset_csv(DEFAULT_DATA, scenarios=1200, seed=42)

def ensure_model():
    if not BUNDLE.exists():
        train_all()

def train_all():
    ensure_default_data(); path=active_path(); X,y=load_scenarios_from_csv(path)
    robust, mr,sr,hr, ar=train_gcn(X,y,noise_aware=True,epochs=55,seed=42)
    clean, mc,sc,hc, ac=train_gcn(X,y,noise_aware=False,epochs=55,seed=7)
    meta={"dataset":path.name,"scenarios":int(len(X)),"nodes":N_NODES,"robust_val_accuracy":round(ar*100,2),"clean_val_accuracy":round(ac*100,2),
          "robust_last_loss":round(hr[-1]['loss'],4),"clean_last_loss":round(hc[-1]['loss'],4)}
    save_bundle(BUNDLE,robust,clean,mr,sr,mc,sc,meta)
    curve=evaluate_noise_curve(load_bundle(BUNDLE), levels=(0,2,5,8,12,16,20,25,30), scenarios_per_level=80)
    META.write_text(json.dumps(meta,indent=2)); CURVE.write_text(json.dumps(curve,indent=2))
    save_noise_chart(curve)
    save_training_chart(hr,hc)
    return meta

def save_training_chart(hr,hc):
    plt.figure(figsize=(8,4.4))
    plt.plot([h['epoch'] for h in hr],[h['val_accuracy']*100 for h in hr],label='Noise-aware GNN')
    plt.plot([h['epoch'] for h in hc],[h['val_accuracy']*100 for h in hc],label='Clean-trained GNN')
    plt.xlabel('Epoch'); plt.ylabel('Validation accuracy (%)'); plt.title('Training progress'); plt.legend(); plt.grid(alpha=.2); plt.tight_layout()
    plt.savefig(PLOTS/'training_accuracy.png',dpi=150); plt.close()

def save_noise_chart(curve):
    plt.figure(figsize=(8,4.4))
    x=[r['noise'] for r in curve]
    plt.plot(x,[r['robust_accuracy']*100 for r in curve],marker='o',label='Noise-aware GNN')
    plt.plot(x,[r['clean_accuracy']*100 for r in curve],marker='o',label='Clean-trained GNN')
    plt.xlabel('Measurement noise (%)'); plt.ylabel('Exact fault localization accuracy (%)'); plt.title('Robustness under noisy measurements'); plt.legend(); plt.grid(alpha=.25); plt.tight_layout()
    plt.savefig(PLOTS/'noise_robustness.png',dpi=150); plt.close()

def graph_png(probs, actual, predicted, noise):
    g=graph(); pos=nx.kamada_kawai_layout(g)
    fig,ax=plt.subplots(figsize=(10,6.6))
    vals=np.array(probs,float); sizes=260+1600*(vals/(vals.max()+1e-9))
    # Probability heatmap makes the graph explainable.
    nx.draw_networkx_edges(g,pos,ax=ax,width=1.8,edge_color='#93a1b2')
    nodes=nx.draw_networkx_nodes(g,pos,ax=ax,node_size=sizes,node_color=vals,cmap='YlOrRd',vmin=0,vmax=max(.15,float(vals.max())),edgecolors='#263243',linewidths=1.0)
    nx.draw_networkx_labels(g,pos,labels={i:f'B{i}' for i in g.nodes()},font_size=8,font_weight='bold',ax=ax)
    # True fault and predicted node use large rings.
    nx.draw_networkx_nodes(g,pos,nodelist=[actual],node_size=[1500],node_color='none',edgecolors='#00a36c',linewidths=4,ax=ax)
    nx.draw_networkx_nodes(g,pos,nodelist=[predicted],node_size=[1150],node_color='none',edgecolors='#1f3a93',linewidths=4,ax=ax)
    cb=fig.colorbar(nodes,ax=ax,fraction=.03,pad=.02); cb.set_label('GNN fault probability')
    ax.set_title(f'Power Distribution Graph — noise {noise:.1f}%\nGreen ring = true fault | Blue ring = GNN prediction | node size/color = predicted probability',fontsize=11)
    ax.axis('off'); fig.tight_layout()
    bio=io.BytesIO(); fig.savefig(bio,format='png',dpi=155,bbox_inches='tight'); plt.close(fig)
    return base64.b64encode(bio.getvalue()).decode('ascii')

@app.route('/')
def home():
    ensure_default_data(); meta=load_metrics(); curve=json.loads(CURVE.read_text()) if CURVE.exists() else []
    return render_template('home.html',meta=meta,curve=curve)

@app.route('/data',methods=['GET','POST'])
def data_page():
    ensure_default_data()
    if request.method=='POST':
        mode=request.form.get('mode')
        if mode=='reset':
            if ACTIVE_DATA.exists(): ACTIVE_DATA.unlink()
            flash('Using included synthetic training dataset.','ok'); return redirect(url_for('data_page'))
        f=request.files.get('dataset')
        if not f or not f.filename: flash('Choose a CSV file.','warn'); return redirect(url_for('data_page'))
        try:
            df=pd.read_csv(f); tmp=DATA/'_check.csv'; df.to_csv(tmp,index=False); X,y=load_scenarios_from_csv(tmp); tmp.replace(ACTIVE_DATA)
            flash(f'Dataset accepted: {len(X)} complete graph scenarios.','ok')
        except Exception as e:
            try: tmp.unlink()
            except: pass
            flash('Dataset rejected: '+str(e),'bad')
        return redirect(url_for('data_page'))
    path=active_path(); df=pd.read_csv(path); scen=df[['scenario_id','true_fault_node','noise_pct']].drop_duplicates().head(12)
    return render_template('data.html',name=path.name,rows=len(df),scenarios=df['scenario_id'].nunique(),preview=scen.to_dict('records'))

@app.route('/train',methods=['GET','POST'])
def train_page():
    if request.method=='POST':
        try: meta=train_all(); flash('Both GNN models trained and robustness test completed.','ok')
        except Exception as e: flash('Training failed: '+str(e),'bad')
        return redirect(url_for('train_page'))
    return render_template('train.html',meta=load_metrics(),model_exists=BUNDLE.exists())

@app.route('/localize',methods=['GET','POST'])
def localize():
    ensure_model(); result=None
    defaults={'fault_node':12,'noise_pct':8.0,'model':'robust'}
    if request.method=='POST':
        try:
            fault=int(request.form.get('fault_node',12)); noise=float(request.form.get('noise_pct',8)); which=request.form.get('model','robust')
            fault=max(1,min(N_NODES-1,fault)); noise=max(0,min(30,noise))
            seed=int(request.form.get('seed',12345) or 12345)
            X,y=make_scenario(fault,noise,seed)
            b=load_bundle(BUNDLE)
            if which=='clean': model,mean,std=b['clean_model'],b['mean_c'],b['std_c']
            else: model,mean,std=b['robust_model'],b['mean_r'],b['std_r']
            pred,probs,order=predict(model,X,mean,std)
            top=[]
            for rank,n in enumerate(order[:5],1):
                top.append({'rank':rank,'node':int(n),'prob':round(float(probs[n])*100,2),'distance':graph_distance(n,y)})
            result={'actual':y,'predicted':pred,'confidence':round(float(probs[pred])*100,2),'distance':graph_distance(pred,y),'correct':pred==y,
                    'noise':noise,'model':'Noise-aware GNN' if which=='robust' else 'Clean-trained GNN','top':top,
                    'image':graph_png(probs,y,pred,noise)}
            defaults={'fault_node':fault,'noise_pct':noise,'model':which}
        except Exception as e: flash('Localization failed: '+str(e),'bad')
    return render_template('localize.html',result=result,defaults=defaults,nodes=list(range(1,N_NODES)))

@app.route('/robustness')
def robustness():
    ensure_model(); curve=json.loads(CURVE.read_text()) if CURVE.exists() else []
    return render_template('robustness.html',curve=curve)

@app.route('/download/<name>')
def download(name):
    allowed={'synthetic_power_fault_training.csv','noisy_test_examples.csv'}
    if name not in allowed: return 'Not found',404
    return send_from_directory(DATA,name,as_attachment=True)

if __name__=='__main__':
    ensure_default_data()
    print('Open http://127.0.0.1:5000')
    app.run(host='127.0.0.1',port=5000,debug=False)
