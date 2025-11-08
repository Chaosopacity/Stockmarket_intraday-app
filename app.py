import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta, time as dt_time
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import SAC, TD3
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.noise import NormalActionNoise
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json
import os
import warnings
import pytz
warnings.filterwarnings('ignore')

st.set_page_config(page_title="RL Trading System", layout="wide")


class DataPipeline:
    """
    Handles data downloading, cleaning, and feature engineering for trading strategies.
    Supports both daily and intraday (15-min) data with Yahoo Finance limitations.
    """
    
    def __init__(self, stock_symbol, start_date, end_date=None):
        self.stock_symbol = stock_symbol
        self.start_date = start_date
        self.end_date = end_date or datetime.now().strftime('%Y-%m-%d')
        self.stock_data = None
        self.nifty_data = None
        self.vix_data = None
        
    def download_data(self, interval='1d'):
        """Download stock data from Yahoo Finance with proper error handling"""
        try:
            stock = yf.Ticker(self.stock_symbol)
            
            if interval == '15m':
                self.stock_data = stock.history(period='60d', interval=interval, auto_adjust=True)
            else:
                self.stock_data = stock.history(start=self.start_date, end=self.end_date, 
                                               interval=interval, auto_adjust=True)
            
            if len(self.stock_data) == 0:
                return False
                
            self.stock_data.columns = [col.lower() for col in self.stock_data.columns]
            
            if interval == '1d':
                nifty = yf.Ticker("^NSEI")
                self.nifty_data = nifty.history(start=self.start_date, end=self.end_date, 
                                               interval=interval, auto_adjust=True)
                self.nifty_data.columns = [col.lower() for col in self.nifty_data.columns]
                self.vix_data = self._calculate_vix_proxy(self.nifty_data)
            else:
                self.nifty_data = None
                self.vix_data = None
                self.stock_data = self._add_intraday_vwap(self.stock_data)
            
            return True
        except Exception as e:
            st.error(f"Download error: {e}")
            return False
    
    def _add_intraday_vwap(self, df):
        """Add session VWAP with proper handling of limited data"""
        df = df.copy()
        
        if len(df) < 10:
            st.error(f"Insufficient data: only {len(df)} bars")
            return df
        
        df['typical_price'] = (df['high'] + df['low'] + df['close']) / 3
        df['date'] = df.index.date
        df['pv'] = df['typical_price'] * df['volume']
        
        df['cum_pv'] = df.groupby('date')['pv'].cumsum()
        df['cum_volume'] = df.groupby('date')['volume'].cumsum()
        df['vwap'] = df['cum_pv'] / (df['cum_volume'] + 1e-10)
        
        df['vwap'] = df['vwap'].fillna(method='ffill').fillna(method='bfill').fillna(df['close'])
        
        window_size = min(26, len(df) // 2)
        pv_roll = (df['typical_price'] * df['volume']).rolling(window=window_size, min_periods=1).sum()
        vol_roll = df['volume'].rolling(window=window_size, min_periods=1).sum()
        df['vwap_rolling'] = pv_roll / (vol_roll + 1e-10)
        df['vwap_rolling'] = df['vwap_rolling'].fillna(method='ffill').fillna(method='bfill').fillna(df['close'])
        
        df = df.drop(['typical_price', 'date', 'pv', 'cum_pv', 'cum_volume'], axis=1)
        
        return df
        
    def _calculate_vix_proxy(self, data):
        """Calculate VIX proxy from Nifty returns"""
        vix_proxy = data[['close']].copy()
        vix_proxy['close'] = data['close'].pct_change().rolling(20, min_periods=1).std() * np.sqrt(252) * 100
        vix_proxy['close'] = vix_proxy['close'].fillna(15)
        return vix_proxy
        
    def clean_data(self):
        """Remove duplicates, fill missing values, and filter zero volume days"""
        self.stock_data = self.stock_data[~self.stock_data.index.duplicated(keep='first')]
        self.stock_data = self.stock_data.ffill().bfill()
        
        if self.nifty_data is not None:
            for df in [self.nifty_data, self.vix_data]:
                if df is not None:
                    df.ffill(inplace=True)
                    df.bfill(inplace=True)
        
        zero_vol_mask = self.stock_data['volume'] == 0
        if zero_vol_mask.sum() > 0:
            self.stock_data = self.stock_data[~zero_vol_mask]
        
        return True
        
    def align_dates(self):
        """Align stock and market index dates"""
        if self.nifty_data is not None and len(self.nifty_data) > 0:
            common_dates = self.stock_data.index.intersection(self.nifty_data.index)
            self.stock_data = self.stock_data.loc[common_dates]
            self.nifty_data = self.nifty_data.loc[common_dates]
            self.vix_data = self.vix_data.loc[common_dates]
            return len(common_dates)
        return len(self.stock_data)
        
    def calculate_features(self):
        """Calculate technical indicators and features"""
        df = self.stock_data.copy()
        
        df['returns_1d'] = df['close'].pct_change(1).fillna(0)
        df['returns_5d'] = df['close'].pct_change(5).fillna(0)
        df['volatility_20d'] = df['close'].pct_change().rolling(20, min_periods=1).std().fillna(0)
        
        df['ma_20'] = df['close'].rolling(20, min_periods=1).mean()
        df['price_vs_ma20'] = (df['close'] - df['ma_20']) / (df['ma_20'] + 1e-10)
        df['price_vs_ma20'] = df['price_vs_ma20'].fillna(0)
        
        df['rsi_14'] = self._calculate_rsi(df, 14)
        df['volume_ratio'] = df['volume'] / (df['volume'].rolling(20, min_periods=1).mean() + 1e-10)
        df['volume_ratio'] = df['volume_ratio'].fillna(1.0)
        df['atr_14'] = self._calculate_atr(df, 14)
        
        if self.nifty_data is not None and len(self.nifty_data) > 0:
            df['nifty_return_5d'] = self.nifty_data['close'].pct_change(5).fillna(0)
            df['vix_level'] = self.vix_data['close'].fillna(15)
            df['relative_strength'] = (df['returns_5d'] - df['nifty_return_5d']).fillna(0)
        
        df = df.fillna(0)
        df = df.replace([np.inf, -np.inf], 0)
        
        self.stock_data = df
        return True
        
    def _calculate_atr(self, df, period):
        """Calculate Average True Range with proper NaN handling"""
        high = df['high']
        low = df['low']
        close = df['close']
        
        tr1 = high - low
        tr2 = abs(high - close.shift())
        tr3 = abs(low - close.shift())
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = tr.rolling(period, min_periods=1).mean()
        atr = atr.fillna(0)
        return atr
        
    def _calculate_rsi(self, df, period):
        """Calculate Relative Strength Index with proper NaN handling"""
        delta = df['close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period, min_periods=1).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period, min_periods=1).mean()
        rs = gain / (loss + 1e-10)
        rsi = 100 - (100 / (1 + rs))
        rsi = rsi.fillna(50)
        return rsi
        
    def get_data(self):
        """Return processed data"""
        return {
            'stock': self.stock_data,
            'nifty': self.nifty_data,
            'vix': self.vix_data
        }


class DailyTradingEnvironment(gym.Env):
    """
    Daily swing trading environment with proper position management.
    Holds positions for multiple days with stop-loss and take-profit.
    """
    
    def __init__(self, stock_data, nifty_data, vix_data, initial_balance=100000, 
                 transaction_cost=0.0005, lookback_window=21):
        super(DailyTradingEnvironment, self).__init__()
        
        self.stock_data = stock_data.copy().reset_index(drop=True)
        self.nifty_data = nifty_data.copy().reset_index(drop=True) if nifty_data is not None else None
        self.vix_data = vix_data.copy().reset_index(drop=True) if vix_data is not None else None
        
        self.initial_balance = initial_balance
        self.transaction_cost = transaction_cost
        self.lookback = lookback_window
        
        self.action_space = spaces.Box(low=-1, high=1, shape=(1,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-5, high=5, shape=(15,), dtype=np.float32)
        
        self.current_step = 0
        self.max_steps = len(stock_data) - 2
        
        self.balance = initial_balance
        self.position = 0
        self.entry_price = 0
        self.entry_step = 0
        self.shares_held = 0
        self.flat_steps = 0
        
        self.portfolio_values = []
        self.trades = []
        self.actions_history = []
        self.daily_returns = []
        
        self.stop_loss_pct = 0.025
        self.take_profit_pct = 0.06
        self.max_hold_days = 25
        
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        if hasattr(self, '_eval_mode') and self._eval_mode:
            self.current_step = self.lookback + 1
        else:
            self.current_step = np.random.randint(
                self.lookback + 50,
                max(self.lookback + 51, self.max_steps - 200)
            )
        
        self.balance = self.initial_balance
        self.position = 0
        self.entry_price = 0
        self.entry_step = 0
        self.shares_held = 0
        self.flat_steps = 0
        
        self.portfolio_values = [self.initial_balance]
        self.trades = []
        self.actions_history = []
        self.daily_returns = []
        
        state = self._get_state()
        return state, {}
    
    def set_eval_mode(self, eval_mode=True):
        self._eval_mode = eval_mode
        
    def _get_state(self):
        """Get current state with properly scaled features and NaN protection"""
        idx = self.current_step
        
        if idx < self.lookback:
            return np.zeros(15, dtype=np.float32)
        
        features = []
        
        returns_1d = self.stock_data['returns_1d'].iloc[idx] if idx >= 1 else 0
        returns_5d = self.stock_data['returns_5d'].iloc[idx] if idx >= 5 else 0
        volatility_20d = self.stock_data['volatility_20d'].iloc[idx] if idx >= 20 else 0
        price_vs_ma20 = self.stock_data['price_vs_ma20'].iloc[idx] if idx >= 20 else 0
        
        features.append(np.clip(returns_1d * 20, -3, 3))
        features.append(np.clip(returns_5d * 20, -3, 3))
        features.append(np.clip(volatility_20d * 50, 0, 3))
        features.append(np.clip(price_vs_ma20 * 5, -3, 3))
        
        rsi = self.stock_data['rsi_14'].iloc[idx] if idx >= 14 else 50
        volume_ratio = self.stock_data['volume_ratio'].iloc[idx] if idx >= 20 else 1.0
        atr = self.stock_data['atr_14'].iloc[idx] if idx >= 14 else 0
        
        features.append((rsi - 50) / 50)
        features.append(np.clip(np.log(volume_ratio + 1), -2, 2))
        
        current_close = self.stock_data['close'].iloc[idx]
        atr_normalized = atr / (current_close + 1e-10)
        features.append(np.clip(atr_normalized * 50, 0, 3))
        
        nifty_return_5d = self.stock_data['nifty_return_5d'].iloc[idx] if 'nifty_return_5d' in self.stock_data.columns else 0
        relative_strength = self.stock_data['relative_strength'].iloc[idx] if 'relative_strength' in self.stock_data.columns else 0
        vix_level = self.stock_data['vix_level'].iloc[idx] if 'vix_level' in self.stock_data.columns else 15
        
        features.append(np.clip(nifty_return_5d * 20, -3, 3))
        features.append(np.clip(relative_strength * 20, -3, 3))
        features.append((vix_level - 15) / 15)
        
        features.append(float(self.position))
        
        days_held = self.current_step - self.entry_step if self.position != 0 else 0
        features.append(np.clip(days_held / 10, 0, 3))
        
        unrealized_pnl = 0
        if self.position != 0 and self.shares_held != 0:
            if self.position > 0:
                unrealized_pnl = (current_close - self.entry_price) / self.entry_price
            else:
                unrealized_pnl = (self.entry_price - current_close) / self.entry_price
        features.append(np.clip(unrealized_pnl * 10, -3, 3))
        
        balance_change = (self.balance / self.initial_balance) - 1
        features.append(np.clip(balance_change * 10, -3, 3))
        
        portfolio_value = self.balance
        if self.shares_held != 0:
            portfolio_value += abs(self.shares_held) * current_close
        
        peak = max(self.portfolio_values) if len(self.portfolio_values) > 0 else self.initial_balance
        drawdown = (peak - portfolio_value) / peak
        features.append(np.clip(drawdown * 10, -3, 3))
        
        state = np.array(features, dtype=np.float32)
        state = np.nan_to_num(state, nan=0.0, posinf=3.0, neginf=-3.0)
        state = np.clip(state, -5, 5)
        
        return state
        
    def _should_close_position(self, current_price):
        """Determine if position should be closed based on risk management rules"""
        if self.position == 0:
            return False
        
        if self.position > 0:
            pnl_pct = (current_price - self.entry_price) / self.entry_price
        else:
            pnl_pct = (self.entry_price - current_price) / self.entry_price
        
        if pnl_pct <= -self.stop_loss_pct:
            return True
        
        if pnl_pct >= self.take_profit_pct:
            return True
        
        days_held = self.current_step - self.entry_step
        if days_held >= self.max_hold_days:
            return True
        
        return False
        
    def step(self, action):
        """Execute one step with proper position management and risk-adjusted rewards"""
        if self.current_step >= len(self.stock_data) - 1:
            return self._get_state(), 0, True, False, {}
        
        current_price = self.stock_data['close'].iloc[self.current_step]
        reward = 0
        
        action_value = np.clip(action[0], -1, 1)
        self.actions_history.append(action_value)
        
        should_close = self._should_close_position(current_price)
        
        if self.position != 0 and (should_close or 
           (action_value > 0.35 and self.position < 0) or 
           (action_value < -0.35 and self.position > 0)):
            
            if self.position > 0:
                pnl_pct = (current_price - self.entry_price) / self.entry_price
            else:
                pnl_pct = (self.entry_price - current_price) / self.entry_price
            
            net_pnl_pct = pnl_pct - (2 * self.transaction_cost)
            
            days_held = self.current_step - self.entry_step
            recent_volatility = self.stock_data['volatility_20d'].iloc[self.current_step]
            sharpe_component = net_pnl_pct / (recent_volatility + 1e-6)
            
            if net_pnl_pct > 0:
                reward = sharpe_component * 5 + (net_pnl_pct * 15)
                if net_pnl_pct > 0.02 and days_held >= 5:
                    reward += 2.0
            else:
                reward = sharpe_component * 5 - (abs(net_pnl_pct) * 25)
                if net_pnl_pct < -0.03:
                    reward -= 3.0
            
            pnl_amount = net_pnl_pct * (abs(self.shares_held) * self.entry_price)
            self.balance += (abs(self.shares_held) * self.entry_price) + pnl_amount
            
            self.trades.append({
                'step': self.current_step,
                'action': 'CLOSE',
                'position': self.position,
                'entry_price': self.entry_price,
                'exit_price': current_price,
                'days_held': days_held,
                'pnl_pct': net_pnl_pct,
                'pnl_amount': pnl_amount
            })
            
            self.daily_returns.append(net_pnl_pct)
            
            self.position = 0
            self.shares_held = 0
            self.entry_price = 0
            self.entry_step = 0
            self.flat_steps = 0
            
        elif self.position != 0:
            unrealized_pnl = 0
            if self.position > 0:
                unrealized_pnl = (current_price - self.entry_price) / self.entry_price
            else:
                unrealized_pnl = (self.entry_price - current_price) / self.entry_price
            
            if unrealized_pnl > 0:
                reward = unrealized_pnl * 0.5
            elif unrealized_pnl < -0.02:
                reward = unrealized_pnl * 2.0
            else:
                reward = 0.05
        else:
            self.flat_steps += 1
            if self.flat_steps > 30:
                reward = -1.0
            elif self.flat_steps > 15:
                reward = -0.3
            else:
                reward = -0.05
        
        if self.position == 0:
            if action_value > 0.35:
                new_position = 1
            elif action_value < -0.35:
                new_position = -1
            else:
                new_position = 0
            
            if new_position != 0:
                position_size = 0.95
                capital_to_use = self.balance * position_size
                transaction_fee = capital_to_use * self.transaction_cost
                capital_after_cost = capital_to_use - transaction_fee
                shares = capital_after_cost / current_price
                
                self.shares_held = shares if new_position > 0 else -shares
                self.position = new_position
                self.entry_price = current_price
                self.entry_step = self.current_step
                self.balance -= capital_to_use
                self.flat_steps = 0
                
                reward += 0.1
                
                self.trades.append({
                    'step': self.current_step,
                    'action': 'OPEN',
                    'position': self.position,
                    'entry_price': current_price,
                    'shares': abs(shares),
                    'cost': transaction_fee
                })
        
        portfolio_value = self.balance
        if self.shares_held != 0:
            portfolio_value += abs(self.shares_held) * current_price
        
        self.portfolio_values.append(portfolio_value)
        
        if len(self.portfolio_values) > 1:
            peak = max(self.portfolio_values)
            drawdown = (peak - portfolio_value) / peak
            if drawdown > 0.5:
                reward -= (drawdown - 0.5) * 10
        
        self.current_step += 1
        
        terminated = (self.current_step >= self.max_steps - 1)
        truncated = (portfolio_value <= self.initial_balance * 0.2)
        
        next_state = self._get_state()
        
        info = {
            'balance': self.balance,
            'position': self.position,
            'portfolio_value': portfolio_value,
            'days_held': self.current_step - self.entry_step if self.position != 0 else 0
        }
        
        return next_state, reward, terminated, truncated, info


class IntradayTradingEnvironment(gym.Env):
    """
    Intraday trading environment for 15-minute bars with VWAP-based strategies.
    Handles limited Yahoo Finance data (typically 400-600 bars for 60 days).
    """
    
    def __init__(self, stock_data, initial_balance=100000, transaction_cost=0.0005, lookback=12):
        super(IntradayTradingEnvironment, self).__init__()
        
        self.stock_data = stock_data.reset_index(drop=True)
        self.initial_balance = initial_balance
        self.transaction_cost = transaction_cost
        
        data_length = len(stock_data)
        self.lookback = min(lookback, max(5, data_length // 20))
        
        self.action_space = spaces.Box(low=-1, high=1, shape=(1,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-5, high=5, shape=(14,), dtype=np.float32)
        
        self.current_step = 0
        self.max_steps = data_length - 2
        
        self.balance = initial_balance
        self.position = 0
        self.entry_price = 0
        self.entry_step = 0
        self.shares_held = 0
        self.flat_steps = 0
        
        self.portfolio_values = [initial_balance]
        self.trades = []
        self.actions_history = []
        self.daily_returns = []
        
        self.stop_loss_pct = 0.007
        self.take_profit_pct = 0.015
        self.max_hold_bars = 10
        
        self.vwap_window = min(26, max(10, data_length // 20))
        self.regime_window = min(50, max(20, data_length // 10))
        
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        data_length = len(self.stock_data)
        min_start = self.lookback + 5
        
        if hasattr(self, '_eval_mode') and self._eval_mode:
            self.current_step = min_start
        else:
            max_start = max(min_start + 10, data_length - 50)
            if max_start <= min_start:
                self.current_step = min_start
            else:
                self.current_step = np.random.randint(min_start, max_start)
        
        self.max_steps = data_length - 2
        
        self.balance = self.initial_balance
        self.position = 0
        self.entry_price = 0
        self.entry_step = 0
        self.shares_held = 0
        self.flat_steps = 0
        self.portfolio_values = [self.initial_balance]
        self.trades = []
        self.actions_history = []
        self.daily_returns = []
        
        return self._get_state(), {}
    
    def set_eval_mode(self, eval_mode=True):
        self._eval_mode = eval_mode
        
    def _detect_regime(self, idx, window=None):
        """Detect market regime with adaptive window for limited data"""
        if window is None:
            window = self.regime_window
        
        start_idx = max(0, idx - window)
        if idx - start_idx < 10:
            return 0
        
        prices = self.stock_data['close'].iloc[start_idx:idx]
        
        if len(prices) < 2:
            return 0
        
        returns = prices.pct_change().dropna()
        
        if len(returns) == 0:
            return 0
        
        volatility = returns.std()
        trend_strength = abs(prices.iloc[-1] - prices.iloc[0]) / (prices.iloc[0] + 1e-10)
        
        if volatility < 0.015 and trend_strength < 0.03:
            return 1
        else:
            return 0
        
    def _get_state(self):
        """Get current state with NaN protection and adaptive windows"""
        idx = self.current_step
        
        if idx < self.lookback:
            return np.zeros(14, dtype=np.float32)
        
        features = []
        
        current_close = self.stock_data['close'].iloc[idx]
        
        if 'vwap' in self.stock_data.columns:
            vwap = self.stock_data['vwap'].iloc[idx]
        else:
            vwap = current_close
        
        vwap_deviation = (current_close - vwap) / (vwap + 1e-10)
        features.append(np.clip(vwap_deviation * 100, -3, 3))
        
        if 'vwap_rolling' in self.stock_data.columns:
            vwap_rolling = self.stock_data['vwap_rolling'].iloc[idx]
        else:
            vwap_rolling = vwap
        
        vwap_trend = (vwap - vwap_rolling) / (vwap_rolling + 1e-10)
        features.append(np.clip(vwap_trend * 100, -3, 3))
        
        lookback_slope = min(6, idx)
        if lookback_slope >= 2:
            recent_prices = self.stock_data['close'].iloc[idx-lookback_slope:idx+1]
            if len(recent_prices) > 1:
                recent_returns = recent_prices.pct_change().dropna()
                if len(recent_returns) > 1:
                    slope = np.polyfit(range(len(recent_returns)), recent_returns.values, 1)[0]
                else:
                    slope = 0
            else:
                slope = 0
        else:
            slope = 0
        features.append(np.clip(slope * 1000, -3, 3))
        
        regime = self._detect_regime(idx)
        features.append(float(regime))
        
        vol_window = min(21, idx)
        if vol_window >= 2:
            vol_prices = self.stock_data['close'].iloc[idx-vol_window:idx+1]
            volatility = vol_prices.pct_change().std()
            if np.isnan(volatility) or np.isinf(volatility):
                volatility = 0
        else:
            volatility = 0
        features.append(np.clip(volatility * 100, 0, 3))
        
        vol_ratio_window = min(21, idx)
        if vol_ratio_window >= 2:
            current_volume = self.stock_data['volume'].iloc[idx]
            avg_volume = self.stock_data['volume'].iloc[idx-vol_ratio_window:idx+1].mean()
            volume_ratio = current_volume / (avg_volume + 1e-10)
        else:
            volume_ratio = 1.0
        features.append(np.clip(np.log(volume_ratio + 1), -2, 2))
        
        bars_per_day = 26
        bar_of_day = idx % bars_per_day
        time_of_day = bar_of_day / bars_per_day
        features.append(time_of_day)
        
        rsi = self._calculate_rsi_local(idx, min(14, idx))
        features.append((rsi - 50) / 50)
        
        if idx >= 1:
            last_return = (self.stock_data['close'].iloc[idx] - 
                          self.stock_data['close'].iloc[idx-1]) / (self.stock_data['close'].iloc[idx-1] + 1e-10)
        else:
            last_return = 0
        features.append(np.clip(last_return * 100, -3, 3))
        
        features.append(float(self.position))
        
        bars_held = self.current_step - self.entry_step if self.position != 0 else 0
        features.append(np.clip(bars_held / 5, 0, 3))
        
        if self.position != 0 and self.shares_held != 0:
            if self.position > 0:
                unrealized_pnl = (current_close - self.entry_price) / self.entry_price
            else:
                unrealized_pnl = (self.entry_price - current_close) / self.entry_price
        else:
            unrealized_pnl = 0
        features.append(np.clip(unrealized_pnl * 100, -3, 3))
        
        balance_change = (self.balance / self.initial_balance) - 1
        features.append(np.clip(balance_change * 100, -3, 3))
        
        recent_bars = min(26, idx)
        num_trades_today = len([t for t in self.trades if idx - t['step'] < recent_bars])
        features.append(np.clip(num_trades_today / 5, 0, 3))
        
        state = np.array(features, dtype=np.float32)
        state = np.nan_to_num(state, nan=0.0, posinf=3.0, neginf=-3.0)
        state = np.clip(state, -5, 5)
        
        return state
        
    def _calculate_rsi_local(self, idx, period):
        """Calculate RSI with adaptive period for limited data"""
        if idx < 2:
            return 50
        
        period = min(period, idx)
        prices = self.stock_data['close'].iloc[max(0, idx-period):idx+1]
        
        if len(prices) < 2:
            return 50
        
        delta = prices.diff().dropna()
        
        if len(delta) == 0:
            return 50
        
        gain = (delta.where(delta > 0, 0)).mean()
        loss = (-delta.where(delta < 0, 0)).mean()
        
        if loss == 0 or np.isnan(loss):
            return 100 if gain > 0 else 50
        
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        
        if np.isnan(rsi) or np.isinf(rsi):
            return 50
        
        return rsi
    
    def _should_close_position(self, current_price):
        """Determine if intraday position should be closed"""
        if self.position == 0:
            return False
        
        if self.position > 0:
            pnl_pct = (current_price - self.entry_price) / self.entry_price
        else:
            pnl_pct = (self.entry_price - current_price) / self.entry_price
        
        if pnl_pct <= -self.stop_loss_pct:
            return True
        
        if pnl_pct >= self.take_profit_pct:
            return True
        
        bars_held = self.current_step - self.entry_step
        if bars_held >= self.max_hold_bars:
            return True
        
        bar_of_day = self.current_step % 26
        if bar_of_day >= 24:
            return True
        
        return False
        
    def step(self, action):
        """Execute one step with intraday risk management"""
        if self.current_step >= len(self.stock_data) - 1:
            return self._get_state(), 0, True, False, {}
        
        current_price = self.stock_data['close'].iloc[self.current_step]
        reward = 0
        
        action_value = np.clip(action[0], -1, 1)
        self.actions_history.append(action_value)
        
        should_close = self._should_close_position(current_price)
        
        if self.position != 0 and (should_close or 
           (action_value > 0.4 and self.position < 0) or 
           (action_value < -0.4 and self.position > 0)):
            
            if self.position > 0:
                pnl_pct = (current_price - self.entry_price) / self.entry_price
            else:
                pnl_pct = (self.entry_price - current_price) / self.entry_price
            
            net_pnl_pct = pnl_pct - (2 * self.transaction_cost)
            
            bars_held = self.current_step - self.entry_step
            
            if bars_held > 0 and self.current_step > self.entry_step:
                price_slice = self.stock_data['close'].iloc[self.entry_step:self.current_step+1]
                volatility = price_slice.pct_change().std()
                if np.isnan(volatility) or volatility == 0:
                    volatility = 0.01
            else:
                volatility = 0.01
            
            sharpe_component = net_pnl_pct / (volatility + 1e-6)
            
            if net_pnl_pct > 0:
                reward = sharpe_component * 3 + (net_pnl_pct * 200)
                if net_pnl_pct > 0.005 and bars_held <= 6:
                    reward += 1.0
            else:
                reward = sharpe_component * 3 - (abs(net_pnl_pct) * 300)
            
            pnl_amount = net_pnl_pct * (abs(self.shares_held) * self.entry_price)
            self.balance += (abs(self.shares_held) * self.entry_price) + pnl_amount
            
            self.daily_returns.append(net_pnl_pct)
            
            self.trades.append({
                'step': self.current_step,
                'action': 'CLOSE',
                'position': self.position,
                'entry_price': self.entry_price,
                'exit_price': current_price,
                'bars_held': bars_held,
                'pnl_pct': net_pnl_pct
            })
            
            self.position = 0
            self.shares_held = 0
            self.entry_price = 0
            self.entry_step = 0
            self.flat_steps = 0
            
        elif self.position != 0:
            if self.position > 0:
                unrealized_pnl = (current_price - self.entry_price) / self.entry_price
            else:
                unrealized_pnl = (self.entry_price - current_price) / self.entry_price
            
            if unrealized_pnl > 0:
                reward = unrealized_pnl * 2.0
            elif unrealized_pnl < -0.003:
                reward = unrealized_pnl * 5.0
            else:
                reward = 0.02
        else:
            self.flat_steps += 1
            if self.flat_steps > 5:
                reward = -0.1
            else:
                reward = -0.02
        
        if self.position == 0:
            if 'vwap' in self.stock_data.columns:
                vwap = self.stock_data['vwap'].iloc[self.current_step]
            else:
                vwap = current_price
            
            vwap_deviation = (current_price - vwap) / vwap
            regime = self._detect_regime(self.current_step)
            
            action_magnitude = abs(action_value)
            
            new_position = 0
            
            if action_magnitude > 0.5:
                if action_value > 0.5:
                    new_position = 1
                elif action_value < -0.5:
                    new_position = -1
            elif regime == 1 and action_magnitude > 0.3:
                if action_value > 0.3 and vwap_deviation < -0.002:
                    new_position = 1
                elif action_value < -0.3 and vwap_deviation > 0.002:
                    new_position = -1
            
            if new_position != 0:
                position_size = 0.25
                capital_to_use = self.balance * position_size
                transaction_fee = capital_to_use * self.transaction_cost
                capital_after_cost = capital_to_use - transaction_fee
                
                shares = capital_after_cost / current_price
                
                self.shares_held = shares if new_position > 0 else -shares
                self.position = new_position
                self.entry_price = current_price
                self.entry_step = self.current_step
                self.balance -= capital_to_use
                self.flat_steps = 0
                
                reward += 0.05
                
                self.trades.append({
                    'step': self.current_step,
                    'action': 'OPEN',
                    'position': self.position,
                    'entry_price': current_price
                })
        
        portfolio_value = self.balance
        if self.shares_held != 0:
            portfolio_value += abs(self.shares_held) * current_price
        
        self.portfolio_values.append(portfolio_value)
        
        self.current_step += 1
        
        terminated = (self.current_step >= self.max_steps - 1)
        truncated = (portfolio_value <= self.initial_balance * 0.2)
        
        next_state = self._get_state()
        
        info = {'balance': self.balance, 'portfolio_value': portfolio_value}
        
        return next_state, reward, terminated, truncated, info


class TrainingCallback(BaseCallback):
    """Callback for logging training metrics"""
    
    def __init__(self, verbose=0):
        super(TrainingCallback, self).__init__(verbose)
        self.episode_rewards = []
        self.episode_lengths = []
        self.actor_losses = []
        self.critic_losses = []
        self.step_count = 0
        self.loss_log_interval = 100
        
    def _on_step(self):
        self.step_count += 1
        
        if len(self.locals.get('infos', [])) > 0:
            info = self.locals['infos'][0]
            if 'episode' in info:
                self.episode_rewards.append(info['episode']['r'])
                self.episode_lengths.append(info['episode']['l'])
        
        if self.step_count % self.loss_log_interval == 0:
            try:
                if hasattr(self.model, 'logger') and self.model.logger is not None:
                    actor_loss = self.model.logger.name_to_value.get('train/actor_loss', None)
                    critic_loss = self.model.logger.name_to_value.get('train/critic_loss', None)
                    
                    if actor_loss is not None:
                        self.actor_losses.append(actor_loss)
                    if critic_loss is not None:
                        self.critic_losses.append(critic_loss)
            except:
                pass
        
        return True


def train_model(env, config, total_timesteps=50000, algorithm='SAC', progress_placeholder=None, status_text=None):
    """Train RL model with specified configuration"""
    if algorithm == 'SAC':
        model = SAC(
            'MlpPolicy',
            env,
            learning_rate=config['learning_rate'],
            buffer_size=config['buffer_size'],
            learning_starts=1000,
            batch_size=config['batch_size'],
            gamma=config['gamma'],
            tau=config['tau'],
            ent_coef='auto',
            policy_kwargs=dict(
                net_arch=config['network_arch'],
                log_std_init=-1
            ),
            verbose=0
        )
    else:
        n_actions = env.action_space.shape[-1]
        action_noise = NormalActionNoise(
            mean=np.zeros(n_actions),
            sigma=0.1 * np.ones(n_actions)
        )
        
        model = TD3(
            'MlpPolicy',
            env,
            learning_rate=config['learning_rate'],
            buffer_size=config['buffer_size'],
            learning_starts=1000,
            batch_size=config['batch_size'],
            gamma=config['gamma'],
            tau=config['tau'],
            action_noise=action_noise,
            policy_kwargs=dict(net_arch=config['network_arch']),
            verbose=0
        )
    
    callback = TrainingCallback()
    
    steps_per_update = 1000
    for i in range(0, total_timesteps, steps_per_update):
        remaining = min(steps_per_update, total_timesteps - i)
        model.learn(total_timesteps=remaining, callback=callback, reset_num_timesteps=False)
        
        if progress_placeholder:
            progress = (i + remaining) / total_timesteps
            progress_placeholder.progress(progress)
        
        if status_text and (i + remaining) % 5000 == 0:
            status_text.text(f"Training: {i + remaining}/{total_timesteps} steps")
    
    return model, callback


def evaluate_model(model, stock_data, nifty_data, vix_data, n_eval_episodes=5, env_type='daily'):
    """Evaluate trained model on validation data"""
    episode_portfolios = []
    episode_returns_pct = []
    episode_trades = []
    winning_trades = []
    all_daily_returns = []
    episode_steps = []
    
    for ep in range(n_eval_episodes):
        if env_type == 'daily':
            env = DailyTradingEnvironment(stock_data, nifty_data, vix_data)
            env.set_eval_mode(True)
        else:
            env = IntradayTradingEnvironment(stock_data)
            env.set_eval_mode(True)
            
        obs, _ = env.reset()
        done = False
        steps = 0
        max_episode_steps = len(stock_data) - 50
        
        while not done and steps < max_episode_steps:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            steps += 1
        
        episode_steps.append(steps)
        
        if len(env.portfolio_values) > 1:
            final_return = (env.portfolio_values[-1] - env.initial_balance) / env.initial_balance
            episode_returns_pct.append(final_return)
            episode_portfolios.append(env.portfolio_values)
        
        if len(env.daily_returns) > 0:
            all_daily_returns.extend(env.daily_returns)
        
        num_trades = len([t for t in env.trades if t.get('action') == 'CLOSE'])
        episode_trades.append(num_trades)
        
        closed_trades = [t for t in env.trades if t.get('action') == 'CLOSE']
        if len(closed_trades) > 0:
            wins = sum(1 for t in closed_trades if t.get('pnl_pct', 0) > 0)
            win_rate = wins / len(closed_trades)
            winning_trades.append(win_rate)
    
    if len(all_daily_returns) > 0 and np.std(all_daily_returns) > 0:
        mean_daily_return = np.mean(all_daily_returns)
        std_daily_return = np.std(all_daily_returns)
        sharpe = (mean_daily_return / std_daily_return) * np.sqrt(252)
    else:
        sharpe = 0
    
    max_dd = 0
    if len(episode_portfolios) > 0:
        for pf in episode_portfolios:
            pf_array = np.array(pf)
            running_max = np.maximum.accumulate(pf_array)
            drawdown = (pf_array - running_max) / running_max
            max_dd = max(max_dd, abs(np.min(drawdown)))
    
    metrics = {
        'mean_return': np.mean(episode_returns_pct) if episode_returns_pct else 0,
        'std_return': np.std(episode_returns_pct) if episode_returns_pct else 0,
        'sharpe_ratio': sharpe,
        'max_drawdown': max_dd,
        'avg_trades': np.mean(episode_trades) if episode_trades else 0,
        'win_rate': np.mean(winning_trades) if winning_trades else 0,
        'avg_steps': np.mean(episode_steps) if episode_steps else 0,
        'all_returns': all_daily_returns
    }
    
    return metrics


def calculate_metrics(portfolio_values, initial_balance, daily_returns=None):
    """Calculate performance metrics from portfolio history"""
    if len(portfolio_values) < 2:
        return {
            'total_return': 0,
            'sharpe_ratio': 0,
            'sortino_ratio': 0,
            'max_drawdown': 0,
            'win_rate': 0
        }
    
    total_return = (portfolio_values[-1] - initial_balance) / initial_balance
    
    if daily_returns is not None and len(daily_returns) > 0:
        returns = np.array(daily_returns)
    else:
        pf_returns = np.diff(portfolio_values) / portfolio_values[:-1]
        returns = pf_returns
    
    if len(returns) > 0 and np.std(returns) > 0:
        sharpe_ratio = (np.mean(returns) / np.std(returns)) * np.sqrt(252)
        
        negative_returns = returns[returns < 0]
        if len(negative_returns) > 0:
            sortino_ratio = (np.mean(returns) / np.std(negative_returns)) * np.sqrt(252)
        else:
            sortino_ratio = sharpe_ratio
    else:
        sharpe_ratio = 0
        sortino_ratio = 0
    
    pf_array = np.array(portfolio_values)
    running_max = np.maximum.accumulate(pf_array)
    drawdown = (pf_array - running_max) / running_max
    max_drawdown = abs(np.min(drawdown)) if len(drawdown) > 0 else 0
    
    win_rate = len(returns[returns > 0]) / len(returns) if len(returns) > 0 else 0
    
    return {
        'total_return': total_return,
        'sharpe_ratio': sharpe_ratio,
        'sortino_ratio': sortino_ratio,
        'max_drawdown': max_drawdown,
        'win_rate': win_rate
    }


def plot_training_curves(callback):
    """Plot training progress curves"""
    if len(callback.episode_rewards) == 0:
        fig = go.Figure()
        fig.add_annotation(text="No episode data", xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False)
        return fig
    
    n_plots = 3 if (len(callback.actor_losses) > 0 or len(callback.critic_losses) > 0) else 2
    
    subplot_titles = ['Episode Rewards', 'Episode Lengths']
    if n_plots == 3:
        subplot_titles.append('Training Losses')
    
    fig = make_subplots(rows=n_plots, cols=1, subplot_titles=subplot_titles, vertical_spacing=0.1)
    
    fig.add_trace(go.Scatter(
        y=callback.episode_rewards,
        mode='lines',
        name='Rewards',
        line=dict(color='blue', width=1)
    ), row=1, col=1)
    
    if len(callback.episode_rewards) > 10:
        window = min(20, len(callback.episode_rewards) // 5)
        smoothed = pd.Series(callback.episode_rewards).rolling(window=window, center=True).mean()
        fig.add_trace(go.Scatter(
            y=smoothed,
            mode='lines',
            name='Smoothed',
            line=dict(color='red', width=2)
        ), row=1, col=1)
    
    if len(callback.episode_lengths) > 0:
        fig.add_trace(go.Scatter(
            y=callback.episode_lengths,
            mode='lines',
            name='Lengths',
            line=dict(color='green', width=1)
        ), row=2, col=1)
    
    if n_plots == 3:
        if len(callback.actor_losses) > 0:
            fig.add_trace(go.Scatter(
                y=callback.actor_losses,
                mode='lines',
                name='Actor Loss',
                line=dict(color='orange', width=1)
            ), row=3, col=1)
        
        if len(callback.critic_losses) > 0:
            fig.add_trace(go.Scatter(
                y=callback.critic_losses,
                mode='lines',
                name='Critic Loss',
                line=dict(color='purple', width=1)
            ), row=3, col=1)
    
    fig.update_layout(height=350*n_plots, showlegend=True, template='plotly_dark')
    return fig


def plot_equity_curve(portfolio_values, initial_balance):
    """Plot equity curve showing portfolio performance"""
    returns = [(pv / initial_balance - 1) * 100 for pv in portfolio_values]
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        y=returns,
        mode='lines',
        name='Portfolio Return',
        line=dict(color='#00D9FF', width=2)
    ))
    fig.add_hline(y=0, line_dash="dash", line_color="gray")
    
    final_return = returns[-1]
    max_return = max(returns)
    min_return = min(returns)
    
    fig.add_annotation(
        text=f"Final: {final_return:.2f}%<br>Max: {max_return:.2f}%<br>Min: {min_return:.2f}%",
        xref="paper", yref="paper",
        x=0.02, y=0.98,
        showarrow=False,
        bgcolor="rgba(0,0,0,0.7)",
        bordercolor="#00D9FF",
        borderwidth=2,
        font=dict(color="white", size=12)
    )
    
    fig.update_layout(
        title='Equity Curve',
        xaxis_title='Trading Days',
        yaxis_title='Return (%)',
        height=400,
        template='plotly_dark'
    )
    return fig


def plot_drawdown(portfolio_values, initial_balance):
    """Plot drawdown chart"""
    pf_array = np.array(portfolio_values)
    running_max = np.maximum.accumulate(pf_array)
    drawdown = (pf_array - running_max) / running_max * 100
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        y=drawdown,
        mode='lines',
        fill='tozeroy',
        name='Drawdown',
        line=dict(color='#FF4444', width=2),
        fillcolor='rgba(255, 68, 68, 0.3)'
    ))
    
    max_dd = abs(np.min(drawdown))
    fig.add_annotation(
        text=f"Max DD: {max_dd:.2f}%",
        xref="paper", yref="paper",
        x=0.02, y=0.02,
        showarrow=False,
        bgcolor="rgba(0,0,0,0.7)",
        bordercolor="#FF4444",
        borderwidth=2,
        font=dict(color="white", size=12)
    )
    
    fig.update_layout(
        title='Drawdown Chart',
        xaxis_title='Trading Days',
        yaxis_title='Drawdown (%)',
        height=400,
        template='plotly_dark'
    )
    return fig


def plot_action_distribution(actions):
    """Plot distribution of model actions"""
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=actions,
        nbinsx=50,
        name='Actions',
        marker_color='#FFA500',
        opacity=0.8
    ))
    fig.add_vline(x=-0.35, line_dash="dash", line_color="#FF4444", annotation_text="SHORT")
    fig.add_vline(x=0.35, line_dash="dash", line_color="#00FF00", annotation_text="LONG")
    fig.add_vline(x=0, line_dash="solid", line_color="gray")
    
    fig.update_layout(
        title='Action Distribution',
        xaxis_title='Action Value (-1 to 1)',
        yaxis_title='Frequency',
        height=400,
        template='plotly_dark'
    )
    return fig


def plot_returns_distribution(daily_returns):
    """Plot distribution of daily returns"""
    if len(daily_returns) == 0:
        fig = go.Figure()
        fig.add_annotation(text="No return data", xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False)
        return fig
    
    returns_pct = np.array(daily_returns) * 100
    
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=returns_pct,
        nbinsx=50,
        name='Daily Returns',
        marker_color='#00D9FF',
        opacity=0.8
    ))
    fig.add_vline(x=0, line_dash="dash", line_color="#FF4444")
    fig.add_vline(x=np.mean(returns_pct), line_dash="dot", line_color="#00FF00", annotation_text="Mean")
    
    mean_ret = np.mean(returns_pct)
    std_ret = np.std(returns_pct)
    sharpe = (mean_ret / std_ret) * np.sqrt(252) if std_ret > 0 else 0
    
    fig.add_annotation(
        text=f"Mean: {mean_ret:.3f}%<br>Std: {std_ret:.3f}%<br>Sharpe: {sharpe:.2f}",
        xref="paper", yref="paper",
        x=0.98, y=0.98,
        showarrow=False,
        bgcolor="rgba(0,0,0,0.7)",
        bordercolor="#00D9FF",
        borderwidth=2,
        xanchor='right',
        yanchor='top',
        font=dict(color="white", size=12)
    )
    
    fig.update_layout(
        title='Returns Distribution',
        xaxis_title='Daily Return (%)',
        yaxis_title='Frequency',
        height=400,
        template='plotly_dark'
    )
    return fig


def plot_hyperparameter_comparison(results):
    """Plot comparison of hyperparameter configurations"""
    df = pd.DataFrame([{
        'Config': f"LR:{r['config']['learning_rate']}, BS:{r['config']['batch_size']}",
        'Sharpe': r['metrics']['sharpe_ratio'],
        'Return': r['metrics']['mean_return'] * 100,
        'Win Rate': r['metrics'].get('win_rate', 0) * 100
    } for r in results[:10]])
    
    fig = make_subplots(rows=1, cols=3, subplot_titles=['Sharpe Ratio', 'Return (%)', 'Win Rate (%)'])
    
    fig.add_trace(go.Bar(
        x=df['Config'],
        y=df['Sharpe'],
        name='Sharpe',
        marker_color='#00D9FF'
    ), row=1, col=1)
    
    fig.add_trace(go.Bar(
        x=df['Config'],
        y=df['Return'],
        name='Return',
        marker_color='#00FF88'
    ), row=1, col=2)
    
    fig.add_trace(go.Bar(
        x=df['Config'],
        y=df['Win Rate'],
        name='Win Rate',
        marker_color='#FF6B6B'
    ), row=1, col=3)
    
    fig.update_xaxes(tickangle=-45)
    fig.update_layout(height=500, showlegend=False, template='plotly_dark')
    return fig


st.title("RL Trading System")
st.caption("Professional algorithmic trading system using reinforcement learning")

tab1, tab2, tab3, tab4 = st.tabs([
    "Daily Model Training", 
    "Daily Production", 
    "Intraday Model Training",
    "Real-Time Trading"
])

stock_options = {
    'RELIANCE.NS': 'Reliance',
    'TCS.NS': 'TCS',
    'INFY.NS': 'Infosys',
    'HDFCBANK.NS': 'HDFC Bank',
    'ICICIBANK.NS': 'ICICI Bank',
    'SBIN.NS': 'SBI',
    'BHARTIARTL.NS': 'Bharti Airtel',
    'ITC.NS': 'ITC',
    'HINDUNILVR.NS': 'HUL',
    'LT.NS': 'L&T'
}


with tab1:
    st.header("Daily Model Hyperparameter Tuning")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        selected_stock = st.selectbox("Stock", options=list(stock_options.keys()), 
                                     format_func=lambda x: f"{x} - {stock_options[x]}")
    
    with col2:
        date_range = st.selectbox("Date Range", options=['1 Year', '2 Years', '3 Years'], index=1)
        
        if date_range == '1 Year':
            start_date = (datetime.now() - timedelta(days=365)).strftime('%Y-%m-%d')
        elif date_range == '2 Years':
            start_date = (datetime.now() - timedelta(days=730)).strftime('%Y-%m-%d')
        else:
            start_date = (datetime.now() - timedelta(days=1095)).strftime('%Y-%m-%d')
    
    with col3:
        train_split = st.slider("Train Split (%)", 60, 90, 80)
    
    algorithm = st.selectbox("Algorithm", ['SAC', 'TD3'])
    
    col1, col2 = st.columns(2)
    
    with col1:
        learning_rates = st.multiselect("Learning Rate", options=[0.0001, 0.0003, 0.001], default=[0.0003])
        batch_sizes = st.multiselect("Batch Size", options=[128, 256, 512], default=[256])
    
    with col2:
        gammas = st.multiselect("Gamma", options=[0.95, 0.99], default=[0.99])
        training_timesteps = st.number_input("Training Timesteps", 10000, 100000, 50000, 10000)
    
    test_mode = st.checkbox("Test Mode (5k steps)", value=True)
    
    if st.button("Start Grid Search", type="primary"):
        with st.spinner("Downloading data..."):
            pipeline = DataPipeline(selected_stock, start_date)
            
            if not pipeline.download_data():
                st.error("Failed to download data")
                st.stop()
            
            pipeline.clean_data()
            pipeline.align_dates()
            pipeline.calculate_features()
            
            data = pipeline.get_data()
            stock_data = data['stock']
            
            st.success(f"Data loaded: {len(stock_data)} days")
        
        train_size = int(len(stock_data) * train_split / 100)
        train_data = stock_data.iloc[:train_size]
        val_data = stock_data.iloc[train_size:]
        
        st.info(f"Train: {len(train_data)} days | Validation: {len(val_data)} days")
        
        configs = []
        for lr in learning_rates:
            for bs in batch_sizes:
                for gamma in gammas:
                    configs.append({
                        'learning_rate': lr,
                        'batch_size': bs,
                        'gamma': gamma,
                        'tau': 0.005,
                        'buffer_size': 100000,
                        'network_arch': [256, 256]
                    })
        
        st.info(f"Testing {len(configs)} configurations")
        
        timesteps = 5000 if test_mode else training_timesteps
        
        results = []
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        for i, config in enumerate(configs):
            status_text.text(f"Config {i+1}/{len(configs)}: LR={config['learning_rate']}, BS={config['batch_size']}")
            
            train_env = DailyTradingEnvironment(train_data, data['nifty'], data['vix'])
            
            training_progress = st.empty()
            model, callback = train_model(train_env, config, timesteps, algorithm, training_progress, status_text)
            training_progress.empty()
            
            metrics = evaluate_model(model, val_data, data['nifty'], data['vix'], n_eval_episodes=5, env_type='daily')
            
            results.append({
                'config': config,
                'metrics': metrics,
                'callback': callback,
                'model': model
            })
            
            progress_bar.progress((i + 1) / len(configs))
        
        status_text.text("Complete")
        
        results_sorted = sorted(results, key=lambda x: x['metrics']['sharpe_ratio'], reverse=True)
        
        st.session_state['daily_grid_search_results'] = results_sorted
        st.session_state['daily_best_config'] = results_sorted[0]['config']
        st.session_state['daily_best_algorithm'] = algorithm
        st.session_state['daily_best_model'] = results_sorted[0]['model']
        st.session_state['selected_stock'] = selected_stock
        
        st.success("Grid search completed")
    
    if 'daily_grid_search_results' in st.session_state:
        st.subheader("Results")
        
        results = st.session_state['daily_grid_search_results']
        
        st.plotly_chart(plot_hyperparameter_comparison(results), use_container_width=True)
        
        st.subheader("Top 10 Configurations")
        
        df_top = pd.DataFrame([{
            'Rank': i+1,
            'LR': r['config']['learning_rate'],
            'Batch': r['config']['batch_size'],
            'Gamma': r['config']['gamma'],
            'Sharpe': round(r['metrics']['sharpe_ratio'], 3),
            'Return': round(r['metrics']['mean_return'] * 100, 2),
            'Max DD': round(r['metrics']['max_drawdown'] * 100, 2),
            'Win Rate': round(r['metrics'].get('win_rate', 0) * 100, 2),
            'Avg Steps': round(r['metrics'].get('avg_steps', 0), 1)
        } for i, r in enumerate(results[:10])])
        
        st.dataframe(df_top, use_container_width=True)
        
        st.subheader("Best Configuration")
        
        best_config = st.session_state['daily_best_config']
        best_metrics = results[0]['metrics']
        
        col1, col2, col3, col4, col5 = st.columns(5)
        
        with col1:
            st.metric("Learning Rate", best_config['learning_rate'])
        
        with col2:
            st.metric("Batch Size", best_config['batch_size'])
        
        with col3:
            st.metric("Sharpe Ratio", f"{best_metrics['sharpe_ratio']:.2f}")
        
        with col4:
            st.metric("Mean Return", f"{best_metrics['mean_return']*100:.2f}%")
        
        with col5:
            st.metric("Win Rate", f"{best_metrics.get('win_rate', 0)*100:.2f}%")
        
        if len(results) > 0 and 'callback' in results[0]:
            st.subheader("Training Curves (Best Model)")
            st.plotly_chart(plot_training_curves(results[0]['callback']), use_container_width=True)
        
        if st.button("Save Best Configuration"):
            config_dir = 'configs'
            os.makedirs(config_dir, exist_ok=True)
            
            config_filename = f"{config_dir}/{st.session_state['selected_stock'].replace('.NS', '')}_daily_best.json"
            
            save_data = {
                'config': best_config,
                'algorithm': st.session_state['daily_best_algorithm'],
                'metrics': {
                    'sharpe_ratio': float(best_metrics['sharpe_ratio']),
                    'mean_return': float(best_metrics['mean_return']),
                    'max_drawdown': float(best_metrics['max_drawdown']),
                    'win_rate': float(best_metrics.get('win_rate', 0))
                },
                'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            }
            
            with open(config_filename, 'w') as f:
                json.dump(save_data, f, indent=4)
            
            st.success(f"Saved to {config_filename}")


with tab2:
    st.header("Daily Production Training")
    
    col1, col2 = st.columns(2)
    
    with col1:
        selected_stock_tab2 = st.selectbox("Stock", options=list(stock_options.keys()), 
                                          format_func=lambda x: f"{x} - {stock_options[x]}", 
                                          key='stock_tab2')
    
    with col2:
        config_source = st.radio("Configuration", options=['Load from Tab 1', 'Manual'], index=0)
    
    loaded_algorithm = 'SAC'
    
    if config_source == 'Load from Tab 1':
        config_filename = f"configs/{selected_stock_tab2.replace('.NS', '')}_daily_best.json"
        
        if os.path.exists(config_filename):
            with open(config_filename, 'r') as f:
                loaded_data = json.load(f)
                
            if isinstance(loaded_data, dict) and 'config' in loaded_data:
                loaded_config = loaded_data['config']
                loaded_algorithm = loaded_data.get('algorithm', 'SAC')
                
                st.success(f"Loaded from {config_filename}")
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("LR", loaded_config['learning_rate'])
                    st.metric("Batch", loaded_config['batch_size'])
                
                with col2:
                    st.metric("Gamma", loaded_config['gamma'])
                    st.metric("Algorithm", loaded_algorithm)
                
                with col3:
                    if 'metrics' in loaded_data:
                        st.metric("Prev Sharpe", f"{loaded_data['metrics'].get('sharpe_ratio', 0):.2f}")
                        st.metric("Prev Return", f"{loaded_data['metrics'].get('mean_return', 0)*100:.2f}%")
            else:
                loaded_config = loaded_data
        else:
            st.warning("No saved config. Use Manual mode or train in Tab 1 first.")
            loaded_config = None
    else:
        col1, col2, col3 = st.columns(3)
        
        with col1:
            manual_lr = st.number_input("Learning Rate", 0.00001, 0.01, 0.0003, format="%.5f")
            manual_bs = st.number_input("Batch Size", 32, 1024, 256)
        
        with col2:
            manual_gamma = st.number_input("Gamma", 0.90, 0.999, 0.99, format="%.3f")
            loaded_algorithm = st.selectbox("Algorithm", ['SAC', 'TD3'], index=0)
        
        with col3:
            manual_net = st.selectbox("Network", ['[256, 256]', '[512, 256]'])
        
        loaded_config = {
            'learning_rate': manual_lr,
            'batch_size': manual_bs,
            'gamma': manual_gamma,
            'tau': 0.005,
            'buffer_size': 100000,
            'network_arch': eval(manual_net)
        }
    
    col1, col2 = st.columns(2)
    
    with col1:
        training_period = st.selectbox("Training Period", 
                                      options=['6 Months', '1 Year', '1.5 Years', '2 Years'], 
                                      index=2)
        
        if training_period == '6 Months':
            train_start = (datetime.now() - timedelta(days=180)).strftime('%Y-%m-%d')
        elif training_period == '1 Year':
            train_start = (datetime.now() - timedelta(days=365)).strftime('%Y-%m-%d')
        elif training_period == '1.5 Years':
            train_start = (datetime.now() - timedelta(days=547)).strftime('%Y-%m-%d')
        else:
            train_start = (datetime.now() - timedelta(days=730)).strftime('%Y-%m-%d')
    
    with col2:
        prod_timesteps = st.number_input("Training Timesteps", 10000, 200000, 50000, 10000, key='prod_steps')
    
    test_prod = st.checkbox("Test Mode (5k steps)", key='test_prod', value=True)
    
    if st.button("Start Training", type="primary") and loaded_config:
        with st.spinner("Loading data..."):
            pipeline_tab2 = DataPipeline(selected_stock_tab2, train_start)
            
            if not pipeline_tab2.download_data():
                st.error("Failed to download data")
                st.stop()
            
            pipeline_tab2.clean_data()
            pipeline_tab2.align_dates()
            pipeline_tab2.calculate_features()
            
            data_tab2 = pipeline_tab2.get_data()
            stock_data_tab2 = data_tab2['stock']
            
            st.success(f"Data loaded: {len(stock_data_tab2)} days")
        
        train_size_tab2 = int(len(stock_data_tab2) * 0.8)
        train_data_tab2 = stock_data_tab2.iloc[:train_size_tab2]
        val_data_tab2 = stock_data_tab2.iloc[train_size_tab2:]
        
        timesteps_prod = 5000 if test_prod else prod_timesteps
        
        with st.spinner("Training model..."):
            env_tab2 = DailyTradingEnvironment(train_data_tab2, data_tab2['nifty'], data_tab2['vix'])
            
            progress_bar_tab2 = st.progress(0)
            status_tab2 = st.empty()
            
            model_tab2, callback_tab2 = train_model(env_tab2, loaded_config, timesteps_prod, 
                                                    loaded_algorithm, progress_bar_tab2, status_tab2)
            
            progress_bar_tab2.empty()
            status_tab2.empty()
            
            st.success("Training complete")
        
        st.subheader("Training Curves")
        st.plotly_chart(plot_training_curves(callback_tab2), use_container_width=True)
        
        with st.spinner("Evaluating on validation set..."):
            val_env_tab2 = DailyTradingEnvironment(val_data_tab2, data_tab2['nifty'], data_tab2['vix'])
            val_env_tab2.set_eval_mode(True)
            
            obs, _ = val_env_tab2.reset()
            done = False
            
            step_count = 0
            max_steps = len(val_data_tab2) - 50
            
            while not done and step_count < max_steps:
                action, _ = model_tab2.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = val_env_tab2.step(action)
                done = terminated or truncated
                step_count += 1
            
            metrics_tab2 = calculate_metrics(val_env_tab2.portfolio_values, 
                                            val_env_tab2.initial_balance,
                                            val_env_tab2.daily_returns)
            
            st.success(f"Evaluation complete: {step_count} steps, {len(val_env_tab2.trades)} trades")
        
        st.subheader("Performance Metrics")
        
        col1, col2, col3, col4, col5 = st.columns(5)
        
        with col1:
            st.metric("Total Return", f"{metrics_tab2['total_return']*100:.2f}%", 
                     delta=f"{metrics_tab2['total_return']*100:.2f}%")
        
        with col2:
            st.metric("Sharpe Ratio", f"{metrics_tab2['sharpe_ratio']:.2f}",
                     delta="Good" if metrics_tab2['sharpe_ratio'] > 0.5 else "Needs Work")
        
        with col3:
            st.metric("Sortino Ratio", f"{metrics_tab2['sortino_ratio']:.2f}")
        
        with col4:
            st.metric("Max Drawdown", f"{metrics_tab2['max_drawdown']*100:.2f}%",
                     delta=f"-{metrics_tab2['max_drawdown']*100:.2f}%", delta_color="inverse")
        
        with col5:
            st.metric("Win Rate", f"{metrics_tab2['win_rate']*100:.2f}%",
                     delta="Good" if metrics_tab2['win_rate'] > 0.5 else "Improve")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.plotly_chart(plot_equity_curve(val_env_tab2.portfolio_values, 
                                             val_env_tab2.initial_balance), 
                           use_container_width=True)
        
        with col2:
            st.plotly_chart(plot_drawdown(val_env_tab2.portfolio_values, 
                                         val_env_tab2.initial_balance), 
                           use_container_width=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            if len(val_env_tab2.daily_returns) > 0:
                st.plotly_chart(plot_returns_distribution(val_env_tab2.daily_returns), 
                              use_container_width=True)
        
        with col2:
            if len(val_env_tab2.actions_history) > 0:
                st.plotly_chart(plot_action_distribution(val_env_tab2.actions_history), 
                              use_container_width=True)
        
        st.subheader("Next Day Prediction")
        
        latest_obs = val_env_tab2._get_state()
        predicted_action, _ = model_tab2.predict(latest_obs, deterministic=True)
        
        predicted_position = np.clip(predicted_action[0], -1, 1)
        predicted_confidence = abs(predicted_position)
        
        if predicted_position > 0.35:
            action_name = 'LONG'
            direction = 'BULLISH'
        elif predicted_position < -0.35:
            action_name = 'SHORT'
            direction = 'BEARISH'
        else:
            action_name = 'FLAT'
            direction = 'NEUTRAL'
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Action", action_name)
        
        with col2:
            st.metric("Direction", direction)
        
        with col3:
            st.metric("Confidence", f"{predicted_confidence*100:.0f}%")
        
        with col4:
            st.metric("Action Value", f"{predicted_position:.3f}")
        
        tomorrow_date = (datetime.now() + timedelta(days=1)).strftime('%Y-%m-%d')
        current_price = stock_data_tab2['close'].iloc[-1]
        
        signal_data = {
            'date': tomorrow_date,
            'stock': selected_stock_tab2,
            'current_price': float(current_price),
            'action': action_name,
            'action_value': float(predicted_position),
            'confidence': float(predicted_confidence),
            'direction': direction,
            'performance': {
                'sharpe': float(metrics_tab2['sharpe_ratio']),
                'total_return': float(metrics_tab2['total_return']),
                'max_drawdown': float(metrics_tab2['max_drawdown']),
                'win_rate': float(metrics_tab2['win_rate'])
            }
        }
        
        st.json(signal_data)
        
        if st.button("Save Model & Signal"):
            model_dir = 'models'
            signal_dir = 'signals'
            
            os.makedirs(model_dir, exist_ok=True)
            os.makedirs(signal_dir, exist_ok=True)
            
            model_filename = f"{model_dir}/{loaded_algorithm.lower()}_{selected_stock_tab2.replace('.NS', '')}_{datetime.now().strftime('%Y%m%d')}.zip"
            model_tab2.save(model_filename)
            
            signal_filename = f"{signal_dir}/{selected_stock_tab2.replace('.NS', '')}_{tomorrow_date}.json"
            with open(signal_filename, 'w') as f:
                json.dump(signal_data, f, indent=4)
            
            st.session_state['daily_signal'] = action_name
            st.session_state['daily_position'] = predicted_position
            st.session_state['daily_direction'] = direction
            
            st.success(f"Model: {model_filename}")
            st.success(f"Signal: {signal_filename}")


with tab3:
    st.header("Intraday Model Training (15-min bars)")
    
    st.info("Yahoo Finance limits: Typically 400-600 bars (60 days of 15-min data)")
    
    col1, col2 = st.columns(2)
    
    with col1:
        stock_tab3 = st.selectbox("Stock", list(stock_options.keys()), 
                                 format_func=lambda x: f"{x} - {stock_options[x]}", key='stock3')
    
    with col2:
        st.info("Data period: 60 days (Yahoo limit)")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        intraday_lrs = st.multiselect("Learning Rate", [0.0001, 0.0003, 0.001], 
                                     default=[0.0003], key='intraday_lr')
    
    with col2:
        intraday_batch = st.multiselect("Batch Size", [64, 128, 256], 
                                       default=[128], key='intraday_batch')
    
    with col3:
        intraday_gamma = st.multiselect("Gamma", [0.95, 0.99], 
                                       default=[0.99], key='intraday_gamma')
    
    intraday_algorithm = st.selectbox("Algorithm", ['SAC', 'TD3'], key='intraday_algo')
    
    intraday_steps = st.number_input("Training Steps", 5000, 50000, 10000, 5000, key='intraday_steps')
    
    test_intraday = st.checkbox("Test Mode (5k steps)", key='test_intraday', value=True)
    
    if st.button("Start Intraday Training", type="primary"):
        with st.spinner("Downloading 15-minute data (60 days max from Yahoo)..."):
            ticker_tab3 = yf.Ticker(stock_tab3)
            
            try:
                intraday_data = ticker_tab3.history(period='60d', interval='15m', auto_adjust=True)
            except Exception as e:
                st.error(f"Download failed: {e}")
                st.stop()
            
            if intraday_data is None or len(intraday_data) == 0:
                st.error("No data received")
                st.stop()
            
            st.success(f"Downloaded: {len(intraday_data)} bars")
            
            if len(intraday_data) < 100:
                st.error(f"Insufficient data: {len(intraday_data)} bars. Need at least 100.")
                st.warning("This stock may have low liquidity or trading restrictions. Try a different stock.")
                st.stop()
            
            intraday_data.columns = [col.lower() for col in intraday_data.columns]
            intraday_data = intraday_data.ffill().bfill()
            intraday_data = intraday_data.dropna()
            
            intraday_data['typical_price'] = (intraday_data['high'] + intraday_data['low'] + intraday_data['close']) / 3
            intraday_data['date'] = intraday_data.index.date
            intraday_data['pv'] = intraday_data['typical_price'] * intraday_data['volume']
            intraday_data['cum_pv'] = intraday_data.groupby('date')['pv'].cumsum()
            intraday_data['cum_volume'] = intraday_data.groupby('date')['volume'].cumsum()
            intraday_data['vwap'] = intraday_data['cum_pv'] / (intraday_data['cum_volume'] + 1e-10)
            intraday_data['vwap'] = intraday_data['vwap'].fillna(method='ffill').fillna(method='bfill').fillna(intraday_data['close'])
            
            window_size = min(26, len(intraday_data) // 2)
            pv_roll = (intraday_data['typical_price'] * intraday_data['volume']).rolling(window=window_size, min_periods=1).sum()
            vol_roll = intraday_data['volume'].rolling(window=window_size, min_periods=1).sum()
            intraday_data['vwap_rolling'] = pv_roll / (vol_roll + 1e-10)
            intraday_data['vwap_rolling'] = intraday_data['vwap_rolling'].fillna(method='ffill').fillna(method='bfill').fillna(intraday_data['close'])
            
            intraday_data = intraday_data.drop(['typical_price', 'date', 'pv', 'cum_pv', 'cum_volume'], axis=1)
            
            st.success(f"Processed: {len(intraday_data)} bars with VWAP")
        
        train_size3 = int(len(intraday_data) * 0.75)
        train_data3 = intraday_data.iloc[:train_size3]
        val_data3 = intraday_data.iloc[train_size3:]
        
        if len(train_data3) < 50 or len(val_data3) < 20:
            st.error(f"After split: Train={len(train_data3)}, Val={len(val_data3)}. Need 50+ and 20+")
            st.stop()
        
        st.info(f"Train: {len(train_data3)} bars | Val: {len(val_data3)} bars")
        
        configs3 = []
        for lr in intraday_lrs:
            for bs in intraday_batch:
                for gamma in intraday_gamma:
                    config = {
                        'learning_rate': lr,
                        'batch_size': bs,
                        'gamma': gamma,
                        'tau': 0.005,
                        'buffer_size': 30000,
                        'network_arch': [256, 128]
                    }
                    configs3.append(config)
        
        st.info(f"Testing {len(configs3)} configurations")
        
        timesteps_intra = 5000 if test_intraday else intraday_steps
        
        results3 = []
        progress_bar3 = st.progress(0)
        status_text3 = st.empty()
        
        for i, config in enumerate(configs3):
            status_text3.text(f"Config {i+1}/{len(configs3)}: LR={config['learning_rate']}, BS={config['batch_size']}")
            
            train_env3 = IntradayTradingEnvironment(train_data3)
            
            training_progress3 = st.empty()
            model3, callback3 = train_model(train_env3, config, timesteps_intra, 
                                           intraday_algorithm, training_progress3, status_text3)
            training_progress3.empty()
            
            metrics3 = evaluate_model(model3, val_data3, None, None, 
                                     n_eval_episodes=3, env_type='intraday')
            
            results3.append({
                'config': config,
                'metrics': metrics3,
                'callback': callback3,
                'model': model3
            })
            
            progress_bar3.progress((i + 1) / len(configs3))
        
        status_text3.text("Complete")
        
        results3_sorted = sorted(results3, 
                                key=lambda x: (x['metrics']['sharpe_ratio'], 
                                             x['metrics']['mean_return']), 
                                reverse=True)
        
        st.session_state['intraday_grid_search_results'] = results3_sorted
        st.session_state['intraday_best_config'] = results3_sorted[0]['config']
        st.session_state['intraday_best_algorithm'] = intraday_algorithm
        st.session_state['intraday_best_model'] = results3_sorted[0]['model']
        st.session_state['intraday_stock'] = stock_tab3
        
        st.success("Intraday training completed")
    
    if 'intraday_grid_search_results' in st.session_state:
        st.subheader("Results")
        
        results3 = st.session_state['intraday_grid_search_results']
        
        st.plotly_chart(plot_hyperparameter_comparison(results3), use_container_width=True)
        
        st.subheader("Top Configurations")
        
        df_results3 = pd.DataFrame([{
            'Rank': i+1,
            'LR': r['config']['learning_rate'],
            'Batch': r['config']['batch_size'],
            'Gamma': r['config']['gamma'],
            'Sharpe': round(r['metrics']['sharpe_ratio'], 2),
            'Return': round(r['metrics']['mean_return'] * 100, 2),
            'Max DD': round(r['metrics']['max_drawdown'] * 100, 2),
            'Win Rate': round(r['metrics'].get('win_rate', 0) * 100, 2),
            'Avg Steps': round(r['metrics'].get('avg_steps', 0), 1)
        } for i, r in enumerate(results3[:10])])
        
        st.dataframe(df_results3, use_container_width=True)
        
        best_config3 = st.session_state['intraday_best_config']
        best_metrics3 = results3[0]['metrics']
        
        col1, col2, col3, col4, col5 = st.columns(5)
        
        with col1:
            st.metric("LR", best_config3['learning_rate'])
        with col2:
            st.metric("Batch", best_config3['batch_size'])
        with col3:
            st.metric("Sharpe", f"{best_metrics3['sharpe_ratio']:.2f}")
        with col4:
            st.metric("Return", f"{best_metrics3['mean_return']*100:.2f}%")
        with col5:
            st.metric("Win Rate", f"{best_metrics3.get('win_rate', 0)*100:.2f}%")
        
        if len(results3) > 0 and 'callback' in results3[0]:
            st.subheader("Training Curves (Best Model)")
            st.plotly_chart(plot_training_curves(results3[0]['callback']), use_container_width=True)
        
        if st.button("Save Best Config & Model"):
            os.makedirs('configs', exist_ok=True)
            os.makedirs('models', exist_ok=True)
            
            config_file = f"configs/{st.session_state['intraday_stock'].replace('.NS', '')}_intraday_best.json"
            model_file = f"models/intraday_{st.session_state['intraday_stock'].replace('.NS', '')}_{datetime.now().strftime('%Y%m%d')}.zip"
            
            with open(config_file, 'w') as f:
                json.dump({
                    'config': st.session_state['intraday_best_config'],
                    'algorithm': st.session_state['intraday_best_algorithm'],
                    'metrics': {
                        'sharpe_ratio': float(best_metrics3['sharpe_ratio']),
                        'mean_return': float(best_metrics3['mean_return']),
                        'max_drawdown': float(best_metrics3['max_drawdown']),
                        'win_rate': float(best_metrics3.get('win_rate', 0))
                    },
                    'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                }, f, indent=4)
            
            st.session_state['intraday_best_model'].save(model_file)
            
            st.success(f"Config: {config_file}")
            st.success(f"Model: {model_file}")


with tab4:
    st.header("Real-Time Intraday Trading (15-min)")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        stock_tab4 = st.selectbox("Stock", list(stock_options.keys()), 
                                 format_func=lambda x: f"{x} - {stock_options[x]}", key='stock4')
    
    with col2:
        capital = st.number_input("Capital (Rs)", 10000, 10000000, 100000, 10000)
    
    with col3:
        daily_bias = st.session_state.get('daily_direction', 'NEUTRAL')
        st.metric("Daily Bias (Tab 2)", daily_bias)
    
    ist = pytz.timezone('Asia/Kolkata')
    current_time = datetime.now(ist)
    market_open = dt_time(9, 15)
    market_close = dt_time(15, 30)
    
    is_market_hours = market_open <= current_time.time() <= market_close
    is_weekday = current_time.weekday() < 5
    
    if is_weekday and is_market_hours:
        st.success(f"MARKET OPEN | {current_time.strftime('%H:%M:%S IST')}")
    else:
        st.error(f"MARKET CLOSED | {current_time.strftime('%H:%M:%S IST')}")
    
    auto_refresh = st.checkbox("Enable Auto-Refresh (15 min)", key='auto_refresh')
    
    if auto_refresh:
        refresh_interval = 900
        st.info("Auto-refresh enabled. Page refreshes every 15 min.")
        
        st.components.v1.html(f"""
        <script>
            setTimeout(function(){{
                window.parent.location.reload();
            }}, {refresh_interval * 1000});
        </script>
        <div style='text-align: center; padding: 10px; background: rgba(0,217,255,0.1); border-radius: 5px;'>
            Next auto-refresh in {refresh_interval // 60} minutes
        </div>
        """, height=80)
    
    if st.button("Generate Signal", type="primary"):
        with st.spinner("Fetching live 15-min data..."):
            ticker = yf.Ticker(stock_tab4)
            realtime_data = ticker.history(period='1d', interval='15m', auto_adjust=True)
            
            if realtime_data is None or len(realtime_data) < 5:
                st.error("Unable to fetch sufficient data")
                st.stop()
            
            realtime_data.columns = [col.lower() for col in realtime_data.columns]
            
            realtime_data['typical_price'] = (realtime_data['high'] + realtime_data['low'] + realtime_data['close']) / 3
            realtime_data['date'] = realtime_data.index.date
            realtime_data['pv'] = realtime_data['typical_price'] * realtime_data['volume']
            realtime_data['cum_pv'] = realtime_data.groupby('date')['pv'].cumsum()
            realtime_data['cum_volume'] = realtime_data.groupby('date')['volume'].cumsum()
            realtime_data['vwap'] = realtime_data['cum_pv'] / (realtime_data['cum_volume'] + 1e-10)
            realtime_data['vwap'] = realtime_data['vwap'].fillna(method='ffill').fillna(method='bfill').fillna(realtime_data['close'])
            
            window_size = min(10, len(realtime_data) // 2)
            pv_roll = (realtime_data['typical_price'] * realtime_data['volume']).rolling(window=window_size, min_periods=1).sum()
            vol_roll = realtime_data['volume'].rolling(window=window_size, min_periods=1).sum()
            realtime_data['vwap_rolling'] = pv_roll / (vol_roll + 1e-10)
            realtime_data['vwap_rolling'] = realtime_data['vwap_rolling'].fillna(method='ffill').fillna(method='bfill').fillna(realtime_data['close'])
            
            realtime_data = realtime_data.drop(['typical_price', 'date', 'pv', 'cum_pv', 'cum_volume'], axis=1)
            
            st.success(f"Fetched {len(realtime_data)} bars")
        
        model_live = None
        algo_live = 'SAC'
        
        if 'intraday_best_model' in st.session_state and st.session_state.get('intraday_stock') == stock_tab4:
            model_live = st.session_state['intraday_best_model']
            algo_live = st.session_state.get('intraday_best_algorithm', 'SAC')
            st.info(f"Loaded model from Tab 3 session ({algo_live})")
        else:
            model_file_live = f"models/intraday_{stock_tab4.replace('.NS', '')}_{datetime.now().strftime('%Y%m%d')}.zip"
            
            if not os.path.exists(model_file_live):
                if os.path.exists('models'):
                    model_files = [f for f in os.listdir('models') if 
                                  f.startswith(f"intraday_{stock_tab4.replace('.NS', '')}") and 
                                  f.endswith('.zip')]
                    if model_files:
                        model_file_live = f"models/{sorted(model_files)[-1]}"
                    else:
                        st.error("No intraday model found. Train in Tab 3 first.")
                        st.stop()
                else:
                    st.error("No models directory found. Train in Tab 3 first.")
                    st.stop()
            
            try:
                if 'sac' in model_file_live.lower():
                    model_live = SAC.load(model_file_live)
                    algo_live = 'SAC'
                else:
                    model_live = TD3.load(model_file_live)
                    algo_live = 'TD3'
                
                st.info(f"Loaded from disk: {model_file_live}")
            except Exception as e:
                st.error(f"Failed to load: {e}")
                st.stop()
        
        env_live = IntradayTradingEnvironment(realtime_data, initial_balance=capital)
        obs_live = env_live._get_state()
        
        action_live, _ = model_live.predict(obs_live, deterministic=True)
        action_value = np.clip(action_live[0], -1, 1)
        
        if action_value > 0.4:
            recommended_action = 'LONG'
        elif action_value < -0.4:
            recommended_action = 'SHORT'
        else:
            recommended_action = 'FLAT'
        
        current_price = realtime_data['close'].iloc[-1]
        
        vwap_current = realtime_data['vwap'].iloc[-1]
        vwap_deviation = (current_price - vwap_current) / vwap_current * 100
        
        regime = env_live._detect_regime(len(realtime_data)-1)
        regime_text = "Range-Bound" if regime == 1 else "Trending"
        
        if len(realtime_data) >= 20:
            volatility_current = realtime_data['close'].iloc[-20:].pct_change().std()
        else:
            volatility_current = realtime_data['close'].pct_change().std()
        
        if np.isnan(volatility_current):
            volatility_current = 0.01
        
        risk_per_trade = 0.02
        stop_loss_multiplier = 2.0
        
        stop_loss_distance = max(
            volatility_current * stop_loss_multiplier * current_price,
            current_price * 0.005
        )
        
        position_size_capital = capital * risk_per_trade
        
        if stop_loss_distance > 0:
            shares = int(position_size_capital / stop_loss_distance)
        else:
            shares = 0
        
        entry_price = current_price
        
        if recommended_action == 'LONG':
            stop_loss_price = entry_price - stop_loss_distance
            take_profit_price = entry_price + (stop_loss_distance * 2)
        elif recommended_action == 'SHORT':
            stop_loss_price = entry_price + stop_loss_distance
            take_profit_price = entry_price - (stop_loss_distance * 2)
        else:
            stop_loss_price = entry_price
            take_profit_price = entry_price
        
        st.subheader("Real-Time Signal")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Price", f"Rs {current_price:.2f}")
            st.metric("VWAP", f"Rs {vwap_current:.2f}")
        
        with col2:
            st.metric("VWAP Dev", f"{vwap_deviation:.2f}%")
            st.metric("Volatility", f"{volatility_current*100:.2f}%")
        
        with col3:
            st.metric("Action", recommended_action)
            st.metric("Regime", regime_text)
        
        with col4:
            st.metric("Daily Bias", daily_bias)
            st.metric("Shares", shares)
        
        st.subheader("Trade Parameters")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Entry", f"Rs {entry_price:.2f}")
        
        with col2:
            st.metric("Stop Loss", f"Rs {stop_loss_price:.2f}")
        
        with col3:
            st.metric("Take Profit", f"Rs {take_profit_price:.2f}")
        
        with col4:
            if stop_loss_distance > 0:
                risk_reward = abs((take_profit_price - entry_price) / stop_loss_distance)
            else:
                risk_reward = 0
            st.metric("R:R", f"{risk_reward:.2f}:1")
        
        st.subheader("Trade Quality")
        
        trade_quality_score = 0
        
        if recommended_action == 'LONG':
            if daily_bias in ['BULLISH', 'NEUTRAL']:
                trade_quality_score += 2
                st.success("Bias alignment (BULLISH)")
            else:
                trade_quality_score -= 1
                st.warning("Conflicting bias")
            
            if regime == 1 and vwap_deviation < -0.5:
                trade_quality_score += 2
                st.success("Mean-reversion setup")
            elif regime == 0:
                trade_quality_score += 1
                st.info("Momentum play")
                
        elif recommended_action == 'SHORT':
            if daily_bias in ['BEARISH', 'NEUTRAL']:
                trade_quality_score += 2
                st.success("Bias alignment (BEARISH)")
            else:
                trade_quality_score -= 1
                st.warning("Conflicting bias")
            
            if regime == 1 and vwap_deviation > 0.5:
                trade_quality_score += 2
                st.success("Mean-reversion setup")
            elif regime == 0:
                trade_quality_score += 1
                st.info("Momentum play")
        else:
            st.info("HOLD")
        
        if trade_quality_score >= 3:
            confidence_level = "HIGH"
        elif trade_quality_score >= 1:
            confidence_level = "MEDIUM"
        else:
            confidence_level = "LOW"
        
        st.metric("Confidence", confidence_level)


st.sidebar.header("System Status")
st.sidebar.write(f"**Time:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

st.sidebar.subheader("Model Status")

if 'daily_best_config' in st.session_state:
    st.sidebar.success("Daily Model Ready")
    st.sidebar.write(f"Stock: {st.session_state.get('selected_stock', 'N/A')}")
    st.sidebar.write(f"Algo: {st.session_state.get('daily_best_algorithm', 'N/A')}")
else:
    st.sidebar.warning("Daily - Not Trained")

if 'intraday_best_config' in st.session_state:
    st.sidebar.success("Intraday Model Ready")
    st.sidebar.write(f"Stock: {st.session_state.get('intraday_stock', 'N/A')}")
    st.sidebar.write(f"Algo: {st.session_state.get('intraday_best_algorithm', 'N/A')}")
else:
    st.sidebar.warning("Intraday - Not Trained")

st.sidebar.markdown("---")

st.sidebar.subheader("Quick Stats")

if 'daily_grid_search_results' in st.session_state:
    best_sharpe = st.session_state['daily_grid_search_results'][0]['metrics']['sharpe_ratio']
    best_return = st.session_state['daily_grid_search_results'][0]['metrics']['mean_return']
    st.sidebar.metric("Daily Sharpe", f"{best_sharpe:.2f}")
    st.sidebar.metric("Daily Return", f"{best_return*100:.2f}%")

if 'intraday_grid_search_results' in st.session_state:
    best_return_intra = st.session_state['intraday_grid_search_results'][0]['metrics']['mean_return']
    best_winrate_intra = st.session_state['intraday_grid_search_results'][0]['metrics'].get('win_rate', 0)
    st.sidebar.metric("Intraday Return", f"{best_return_intra*100:.2f}%")
    st.sidebar.metric("Intraday Win", f"{best_winrate_intra*100:.2f}%")

st.sidebar.markdown("---")
st.sidebar.caption("Professional RL Trading System")
st.sidebar.caption("Version 4.1 - Yahoo Finance Optimized")
st.sidebar.caption("Handles limited 15-min data (60 days)")