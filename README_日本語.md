# 競馬期待値分析プログラム

## 起動
Python 3.10〜3.12をインストールし、このフォルダで実行します。

```bash
pip install -r requirements.txt
streamlit run app.py
```

## 必要なCSV（3種類）

### 過去レース結果CSV（1頭1行）
必須: `race_id, horse_no, finish_position`
推奨: `date, course, surface, distance, going, gate, field_size, jockey, trainer, popularity, win_odds`
`finish_position`は確定着順（1が1着）。特徴量には発走前に分かる情報だけを使用します。

### 出走表CSV（1頭1行）
必須: `race_id, horse_no`
過去データと同じ特徴量を可能な限り用意。`finish_position`は不要。任意で`horse_name`を追加できます。

### 馬券オッズCSV（1馬券1行）
必須: `race_id, bet_type, selection, odds`
bet_type: `win/place/quinella/wide/exacta/trio/trifecta` または日本語の馬券名。
selection: 単勝・複勝 `4`、馬連/ワイド `2-4`、馬単 `2>4`、三連複 `2-4-7`、三連単 `2>4>7`。
複勝オッズはレンジではなく採用する数値を入力します。

## 計算の考え方
- ランダムフォレストで各馬の1着確率の元となるスコアを学習
- レース内で正規化して勝率を推定
- Plackett-Luce順位モデルで上位3頭の組み合わせ確率を推定
- 推定確率×入力オッズで期待回収率を計算
- 期待回収率と的中確率を組み合わせ、100円単位で最大1,000円を配分

## 注意
これは試作版です。確率の校正や馬券ごとの相関を完全には扱わず、利益を保証しません。最低100頭・1着データ10件以上を学習の目安としています。まず時系列バックテストとペーパートレードで検証してください。CSVのサンプルは列形式の確認用で、学習にはデータ量が不足しています。
