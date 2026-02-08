#!/usr/bin/env python
# coding: utf-8

# Hidden Markov Models next-candle-prediciton instrument for cyrpto market 
# 
# By @zettnq | I9 prod | @iceninetrading
# 
# 02-08-2026
# 
# Version 0.1 

# In[1]:


#requirments
import pandas as pd
import numpy as np
import ccxt
from datetime import datetime
from hmmlearn import hmm
import matplotlib.pyplot as plt


# In[2]:


#connecting to binance data feed
exchange = ccxt.binance({'enableRateLimit': True})
print(type(exchange))


# In[3]:


#fetching data from binance
ohlcv = exchange.fetch_ohlcv('BTC/USDT', '1d', limit=1000)
print(f"Recieved {len(ohlcv)} candles: {ohlcv[-1]}") 

df = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
df.set_index('timestamp', inplace=True)
df['direction'] = (df['close'] > df['open']).astype(int)

print(f"Loaded {len(df)} candles $$$ Bull: {df.direction.mean():.1%}")
print(df[['open', 'close', 'direction']].head())


# In[4]:


#HMM data
X = df['direction'].values 
train_size = int(0.8 * len(X))
X_train = X[:train_size]

print(f"Trained {len(X_train)}")
print(f"Bull: {X_train.mean():.1%}")
print(f"Head: {X_train[:5]}")


# In[5]:


#Categorical HMM (дискретные данные)
model = hmm.CategoricalHMM(
    n_components=2,
    n_iter=200,
    random_state=42, 
    n_features=2
)

print(f" States: {model.n_components}")
print(f" Features: {model.n_features}")


# In[6]:


#Model training
model.fit(X_train.reshape(-1, 1))

print(f"  Converged: {model.monitor_.converged}")
print(f"  Iterations: {model.monitor_.n_iter}")


# In[7]:


#Matrix 
transmat = model.transmat_
print("(P(next_state | current_state)):")
print(pd.DataFrame(
    transmat,
    columns=['->Bull', '->Bear'], 
    index=['Bull:', 'Bear:']
).round(3))

#Emissions
emitprob = model.emissionprob_
print("\n Emissions Propability:")
print(pd.DataFrame(
    emitprob.reshape(2,2),
    columns=['P(0)', 'P(1)'], 
    index=['State 0', 'State 1']
).round(3))

print(f"\n Start state, Bull={model.startprob_[1]:.1%}")


# In[8]:


#current propability 
#DO NOT USE FOR TRADING. TEST DATA ONLY
last_candle = X[-1:].reshape(1, -1)  
current_state = model.predict(last_candle)[0]
print(f"Current candle {' Bull' if X[-1] else ' Bear'}")
print(f"Current state: {'State 0 (Bull)' if current_state == 0 else 'State 1 (Bear)'}")

#next stage propability
next_state_probs = model.transmat_[current_state]
print(f"\n P(next state $$$ State {current_state}):")
print(f" State 0 (Bull): {next_state_probs[0]:.1%}")
print(f" State 1 (Bear): {next_state_probs[1]:.1%}")
most_likely_next = np.argmax(next_state_probs)
print(f"  The most propability: State {most_likely_next}")

#emission
emit_probs_next = model.emissionprob_[most_likely_next]
print(f"\n Next candle: | State {most_likely_next}:")
print(f"  Bull (1): {emit_probs_next[1]:.1%}")
print(f"  Bear (0): {emit_probs_next[0]:.1%}")

# Propability of the next candle
p_bull_tomorrow = 0
for next_state in [0, 1]:
    p_bull_tomorrow += next_state_probs[next_state] * model.emissionprob_[next_state, 1]

signal = "LONG" if p_bull_tomorrow > 0.55 else "SHORT" if p_bull_tomorrow < 0.45 else "NEUTRAL"
print(f"\n Next candle propability {signal} with {p_bull_tomorrow:.1%}")
print(f"   (threshold: >55% LONG, <45% SHORT)")


# In[9]:


#backtesting
#for V1 version with no real alpha
#this is not executed stats 
#win ratio is a % of succesfull predictions of the next candle direction and for current model should be ~50%
def backtest(model, X_test, y_test=None, version="V1"):
    signals = []
    min_data = max(50, model.n_components * 10)

    for t in range(min_data, len(X_test)-1): 
        history = X_test[:t]
        if len(np.unique(history)) < 2:
            continue

        temp_model = hmm.CategoricalHMM(
            n_components=model.n_components,
            n_features=model.n_features,
            n_iter=200,
            random_state=42
        )

        if version == "V1":
            temp_model.fit(history.reshape(-1, 1))
            current_obs = X_test[t:t+1]
        else:
            temp_model.fit(history)
            current_obs = X_test[t:t+1]

        state_t = temp_model.predict(current_obs)[0]
        signals.append(state_t)

    start_idx = min_data + 1
    end_idx = start_idx + len(signals)
    if y_test is None:
        actual = X_test[start_idx:end_idx].flatten()
    else:
        actual = y_test[start_idx:end_idx]

    winrate = (np.array(signals) == actual).mean() if len(signals) > 0 else 0

    return {
        'winrate': winrate,
        'signals': np.array(signals),
        'actual': np.array(actual),
        'signals': len(signals)
    }

X_test_v1 = X[train_size:].reshape(-1, 1)
results_v1 = backtest(model, X_test_v1, version="V1")

print(f"Data: {results_v1['signals']}")
print(f"Winrate: {results_v1['winrate']:.1%}")

print("THIS IS TEST MODEL. DO NOT USE FOR REAL TRADING ")
print("By @zettnq aka @zettnquant $$$ Ice 9 $$$ @iceninetrading")