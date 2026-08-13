# NBA Breakout Predictor

Built for the AQX Sports Analytics Data Bowl 3.0 Devpost Hackathon.

**Predicts which NBA players are about to break out next season using real historical stats and a trained ML model — flagging efficiency leaps before box scores catch up.**

## Problem

Scouts, fantasy managers, and front offices all want to know one thing early: which players are about to take a leap? Box-score totals (points, rebounds) lag behind the real signal — they tell you what already happened, not what's about to. This project predicts which NBA players are likely to significantly improve their efficiency (PER) *next* season, based on underlying advanced stats from their *current* season: usage rate, true shooting %, age curve, net rating, and more.

## Approach

1. **Data**: Pulled multi-season player stats (base + advanced) directly from the NBA's own stats API via the `nba_api` Python package — real historical data, not a static or pre-packaged dataset.
2. **Labeling**: For every player-season, we look at that same player's PER the *following* season. A jump of 2.5+ PER points is labeled a "breakout." Features only ever come from the current season, so the model never sees the future during training.
3. **Model selection**: Compared Random Forest, Gradient Boosting, and Logistic Regression on identical train/test splits. Random Forest performed best on F1 for the breakout class and was selected as the final model.
4. **Class imbalance handling**: Breakouts are rare (~8% of player-seasons), so the model uses `class_weight="balanced_subsample"`, a lowered decision threshold (0.3 instead of 0.5), and `min_samples_leaf=2` to better capture the minority class.
5. **Dashboard**: Streamlit app with three views — a season-wide breakout leaderboard, a per-player lookup with a plain-English explanation, and a feature-importance view so the "why" behind each prediction is visible.

## Results

- **ROC-AUC**: 0.68
- **F1 (breakout class)**: 0.25
- **Recall (breakout class)**: 0.60 — the model correctly flags 60% of players who go on to have a real breakout season

We deliberately optimized for recall over precision: for a "candidates worth watching" tool, missing a real breakout is more costly than an extra false positive a scout can filter out.

We tested pulling more historical data (back to 2005-06) to see if it would improve results — it didn't meaningfully move F1 or ROC-AUC, which suggests the remaining gap is driven by feature signal strength rather than data volume. Breakouts are often driven by factors outside single-season box-score stats — coaching changes, shifting team roles, injuries to teammates — which this model doesn't capture.

## Actionable Impact

- **Fantasy managers**: identify undervalued breakout candidates before ADP (average draft position) catches up.
- **Front offices / scouts**: flag young, efficient, low-usage players who may be ready for an expanded role.
- **Sports media/analysts**: back "breakout candidate" narratives with a validated model instead of gut feel.

## How to Run

```bash
pip install -r requirements.txt

# 1. Pull real player stats from the NBA stats API
python src/fetch_data.py --start_season 2015-16 --end_season 2023-24

# 2. Build the labeled, model-ready dataset
python src/build_features.py

# 3. Compare models (optional — Random Forest is already selected in train_model.py)
python src/compare_models.py

# 4. Train and evaluate the final model
python src/train_model.py

# 5. Launch the dashboard
streamlit run app.py

## Project Structure
nba-breakout-predictor/
├── app.py                  # Streamlit dashboard
├── requirements.txt
├── src/
│   ├── fetch_data.py       # Pulls raw stats from nba_api
│   ├── build_features.py   # Labels breakouts, builds feature set
│   ├── compare_models.py   # Compares RF / GB / LogReg
│   └── train_model.py      # Trains + evaluates the final Random Forest
└── data/                   # Generated at runtime (not committed)

## Data Source
NBA Stats API, accessed via the open-source nba_api Python package — no proprietary or paid data. PER is approximated using PIE (Player Impact Estimate) scaled to a comparable range, since nba_api’s Advanced measure type returns PIE rather than true PER.

## Limitations

	•	Small positive class (~190 breakout examples across ~2,300 player-seasons) limits how much signal the model can learn.
	•	PIE is used as a PER stand-in, introducing some label noise.
	•	Single-season snapshots miss trajectory signals (e.g., improvement over the prior two seasons) and off-court factors (coaching changes, injuries to teammates) that likely drive real breakouts.