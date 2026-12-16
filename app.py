import io
from collections import defaultdict
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import roc_auc_score, log_loss

st.set_page_config(page_title="競馬期待値分析", page_icon="🏇", layout="wide")
st.title("🏇 競馬期待値分析プログラム")
st.write("過去データから勝率モデルを学習し、入力オッズと比較して期待値を算出します。")

def read_csv(file):
    raw = file.getvalue()
    for enc in ("utf-8-sig", "cp932", "utf-8"):
        try:
            return pd.read_csv(io.BytesIO(raw), encoding=enc)
        except Exception:
            pass
    raise ValueError("CSVを読み込めません。UTF-8またはShift-JISで保存してください。")

def bet_code(x):
    return {"単勝":"win","複勝":"place","馬連":"quinella","ワイド":"wide",
            "馬単":"exacta","三連複":"trio","3連複":"trio",
            "三連単":"trifecta","3連単":"trifecta"}.get(str(x).strip(),str(x).strip().lower())

def ticket_probs(group, strength):
    nums = group.horse_no.astype(str).tolist()
    s = np.maximum(np.asarray(strength,float),1e-10)
    total = s.sum()
    out = defaultdict(float)
    # Plackett-Luce exact ordered top-three probabilities
    for i in range(len(s)):
        p1=s[i]/total
        for j in range(len(s)):
            if j==i: continue
            p2=p1*s[j]/(total-s[i])
            for k in range(len(s)):
                if k==i or k==j: continue
                p=p2*s[k]/(total-s[i]-s[j])
                a,b,c=nums[i],nums[j],nums[k]
                out[("win",a)] += p
                for x in (a,b,c): out[("place",x)] += p
                pair="-".join(sorted((a,b),key=lambda x:(len(x),x)))
                out[("quinella",pair)] += p
                for u,v in ((a,b),(a,c),(b,c)):
                    out[("wide","-".join(sorted((u,v),key=lambda x:(len(x),x))))] += p
                out[("exacta",f"{a}>{b}")] += p
                out[("trio","-".join(sorted((a,b,c),key=lambda x:(len(x),x))))] += p
                out[("trifecta",f"{a}>{b}>{c}")] += p
    return out

def build_and_predict(hist, entries, odds, budget, threshold):
    required_h={"race_id","horse_no","finish_position"}
    required_e={"race_id","horse_no"}
    required_o={"race_id","bet_type","selection","odds"}
    if not required_h.issubset(hist.columns): raise ValueError(f"過去データの必須列：{required_h}")
    if not required_e.issubset(entries.columns): raise ValueError(f"出走表の必須列：{required_e}")
    if not required_o.issubset(odds.columns): raise ValueError(f"オッズCSVの必須列：{required_o}")

    hist=hist.copy(); entries=entries.copy(); odds=odds.copy()
    for df in (hist,entries,odds): df["race_id"]=df["race_id"].astype(str)
    hist["finish_position"]=pd.to_numeric(hist["finish_position"],errors="coerce")
    hist=hist[hist.finish_position.notna()].copy()
    hist["target_win"]=(hist.finish_position==1).astype(int)

    # Only pre-race information may be used as a feature.
    excluded={"race_id","horse_no","horse_name","馬名","date","日付","finish_position","target_win",
              "着順","確定着順","払戻","払戻金","着差","走破タイム","上がり3f"}
    features=[c for c in hist.columns if c not in excluded and
              not any(k in str(c).lower() for k in ("payout","refund","finish","result","着順","払戻","着差","走破")) and
              hist[c].nunique(dropna=True)>1]
    if len(hist)<100 or hist.target_win.sum()<10:
        raise ValueError("学習データ不足です。最低100頭・1着データ10件以上を目安にしてください。")
    if not features: raise ValueError("学習特徴量がありません。距離・馬場・騎手・人気・単勝オッズ等を追加してください。")

    X=hist[features].copy(); y=hist.target_win
    numeric=X.select_dtypes(include=["number","bool"]).columns.tolist()
    categorical=[c for c in features if c not in numeric]
    transformers=[]
    if numeric:
        transformers.append(("num",SimpleImputer(strategy="median"),numeric))
    if categorical:
        transformers.append(("cat",Pipeline([("imputer",SimpleImputer(strategy="most_frequent")),
                                               ("ohe",OneHotEncoder(handle_unknown="ignore"))]),categorical))
    model=Pipeline([("prep",ColumnTransformer(transformers)),
                    ("rf",RandomForestClassifier(n_estimators=300,min_samples_leaf=4,
                         class_weight="balanced_subsample",max_features="sqrt",random_state=42,n_jobs=-1))])

    # Chronological holdout when a usable date column exists.
    datecol="date" if "date" in hist.columns else ("日付" if "日付" in hist.columns else None)
    if datecol:
        dt=pd.to_datetime(hist[datecol],errors="coerce")
    else:
        dt=pd.Series(pd.NaT,index=hist.index)
    if dt.notna().sum()>len(hist)*0.7:
        order=np.argsort(dt.fillna(dt.min()).values)
    else:
        order=np.random.default_rng(42).permutation(len(hist))
    cut=max(1,int(len(order)*0.8)); tr,te=order[:cut],order[cut:]
    model.fit(X.iloc[tr],y.iloc[tr])
    metric={}
    if len(te)>0:
        pv=model.predict_proba(X.iloc[te])[:,list(model.named_steps["rf"].classes_).index(1)]
        if y.iloc[te].nunique()==2: metric["検証AUC"]=roc_auc_score(y.iloc[te],pv)
        metric["検証LogLoss"]=log_loss(y.iloc[te],np.clip(pv,1e-6,1-1e-6),labels=[0,1])
    model.fit(X,y)

    for f in features:
        if f not in entries.columns: entries[f]=np.nan
    raw=model.predict_proba(entries[features])[:,list(model.named_steps["rf"].classes_).index(1)]
    entries=entries.copy(); entries["strength"]=np.maximum(raw,1e-10)
    entries["win_probability"]=entries.groupby("race_id").strength.transform(lambda z:z/z.sum())

    all_tickets=[]
    for rid,g in entries.groupby("race_id",sort=False):
        g=g.reset_index(drop=True)
        pm=ticket_probs(g,g.strength.values)
        ro=odds[odds.race_id==str(rid)]
        for _,r in ro.iterrows():
            typ=bet_code(r.bet_type); sel=str(r.selection).replace(" ","")
            if typ in ("quinella","wide","trio"):
                sel="-".join(sorted(sel.split("-"),key=lambda x:(len(x),x)))
            try: odd=float(r.odds)
            except: continue
            p=pm.get((typ,sel),0.0)
            if odd>1 and p>0:
                all_tickets.append({"race_id":rid,"bet_type":typ,"selection":sel,
                                    "odds":odd,"probability":p,"expected_return":p*odd})
    tickets=pd.DataFrame(all_tickets)
    if tickets.empty: return entries,tickets,pd.DataFrame(),metric,features
    cand=tickets[(tickets.expected_return>=threshold)&(tickets.probability>=0.005)].copy()
    if cand.empty: return entries,tickets,pd.DataFrame(),metric,features
    cand["score"]=(cand.expected_return-1)*np.sqrt(cand.probability)
    rec=[]
    for rid,g in cand.groupby("race_id"):
        g=g.sort_values("score",ascending=False).head(12).copy()
        g["stake"]=(g.score/g.score.sum()*budget//100*100).astype(int)
        left=budget-int(g.stake.sum())
        for ix in g.sort_values("score",ascending=False).index:
            if left>=100: g.loc[ix,"stake"]+=100; left-=100
        g=g[g.stake>0]
        g["expected_payout"]=g.stake*g.expected_return
        rec.append(g)
    recommendations=pd.concat(rec,ignore_index=True) if rec else pd.DataFrame()
    return entries,tickets,recommendations,metric,features

with st.sidebar:
    st.header("設定")
    budget=st.number_input("1レースの予算（円）",100,100000,1000,100)
    threshold=st.slider("購入候補の最低期待回収率",1.00,2.00,1.05,0.01)
    st.caption("1.05は推定払戻期待額が購入額の105%以上という意味です。")

a,b,c=st.columns(3)
with a: hf=st.file_uploader("① 過去レース結果CSV",type="csv")
with b: ef=st.file_uploader("② 出走表CSV",type="csv")
with c: of=st.file_uploader("③ 馬券オッズCSV",type="csv")

with st.expander("CSVの列・馬券選択の書き方"):
    st.markdown("""
**過去結果CSV：** `race_id, horse_no, finish_position` が必須。ほかに `date, course, surface, distance, going, gate, field_size, jockey, trainer, popularity, win_odds` など発走前に分かる列を追加。

**出走表CSV：** `race_id, horse_no` が必須。過去結果と同じ特徴量列を用意。馬名表示用に `horse_name` も可。

**オッズCSV：** `race_id, bet_type, selection, odds` が必須。
- `bet_type`: win / place / quinella / wide / exacta / trio / trifecta（または単勝・複勝・馬連・ワイド・馬単・三連複・三連単）
- `selection`: 単複 `4`、馬連/ワイド/三連複 `2-4` / `2-4-7`、馬単 `2>4`、三連単 `2>4>7`
- 1行につき1つの組み合わせ。複勝オッズはレンジではなく採用する数値を入力。

CSVはUTF-8またはShift-JISに対応。着順・払戻・走破タイム等のレース後情報を出走表に含めないこと。
""")

if hf and ef and of:
    try:
        with st.spinner("CSVを読み込み、モデルを学習しています..."):
            hist=read_csv(hf); entries=read_csv(ef); odds=read_csv(of)
            pred,tickets,recs,metrics,features=build_and_predict(hist,entries,odds,budget,threshold)
        st.success(f"学習完了：{len(hist):,}頭 / 特徴量{len(features)}個")
        if metrics:
            cols=st.columns(len(metrics))
            for col,(k,v) in zip(cols,metrics.items()): col.metric(k,f"{v:.3f}")
        st.warning("これは試作モデルです。推定確率・期待値は保証値ではありません。実購入前に時系列バックテストとペーパートレードで検証してください。")
        for rid in pred.race_id.drop_duplicates():
            st.subheader(f"レース：{rid}")
            g=pred[pred.race_id==rid].sort_values("win_probability",ascending=False).copy()
            g["推定勝率(%)"]=(g.win_probability*100).round(2)
            show=[x for x in ["horse_no","horse_name","馬名","popularity","win_odds","推定勝率(%)"] if x in g.columns]
            st.dataframe(g[show],use_container_width=True,hide_index=True)
            t=tickets[tickets.race_id==rid].sort_values("expected_return",ascending=False).copy()
            if len(t):
                t["推定的中率(%)"]=(t.probability*100).round(2)
                t["期待回収率(%)"]=(t.expected_return*100).round(1)
                st.markdown("**期待値ランキング（入力オッズがある組み合わせのみ）**")
                st.dataframe(t[["bet_type","selection","odds","推定的中率(%)","期待回収率(%)"]].head(30),use_container_width=True,hide_index=True)
            r=recs[recs.race_id==rid].copy() if len(recs) else pd.DataFrame()
            if r.empty:
                st.info("基準を満たす購入候補なし。無理に買わず見送ります。")
            else:
                r["推定的中率(%)"]=(r.probability*100).round(2)
                r["期待回収率(%)"]=(r.expected_return*100).round(1)
                st.markdown("**推奨購入プラン**")
                st.dataframe(r[["bet_type","selection","odds","推定的中率(%)","期待回収率(%)","stake","expected_payout"]].rename(columns={"stake":"購入額","expected_payout":"期待払戻額"}),use_container_width=True,hide_index=True)
                st.metric("購入合計",f"{int(r.stake.sum()):,}円")
        st.download_button("全馬券の分析結果CSVを保存",tickets.to_csv(index=False).encode("utf-8-sig"),"keiba_ev_all_tickets.csv","text/csv")
        if len(recs):
            st.download_button("推奨馬券CSVを保存",recs.to_csv(index=False).encode("utf-8-sig"),"keiba_ev_recommendations.csv","text/csv")
    except Exception as e:
        st.error(f"エラー：{e}")
else:
    st.info("3種類のCSVをアップロードすると分析を開始します。")

st.divider()
st.caption("期待値プラスでも負けることはあります。資金管理を優先し、損失を追いかけないでください。")
