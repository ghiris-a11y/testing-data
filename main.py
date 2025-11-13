import pandas as pd
import numpy as np
import argparse
import os

def calculate_metrics(trades, equity_curve):
    total_pnl = trades['PnL'].sum()
    returns = equity_curve.pct_change().dropna()
    sharpe_ratio = (returns.mean() / returns.std()) * np.sqrt(252) if not returns.empty else 0
    max_drawdown = (equity_curve / equity_curve.cummax() - 1).min()
    calmar_ratio = (returns.mean() * 252) / abs(max_drawdown) if max_drawdown != 0 else 0
    accuracy = (trades['PnL'] > 0).mean() * 100 if not trades.empty else 0
    return total_pnl, sharpe_ratio, calmar_ratio, accuracy, max_drawdown

def moving_average_strategy(df, short_window=10, long_window=30):
    df['SMA_short'] = df['close'].rolling(window=short_window).mean()
    df['SMA_long'] = df['close'].rolling(window=long_window).mean()
    df['Signal'] = 0
    df['Signal'][short_window:] = np.where(df['SMA_short'][short_window:] > df['SMA_long'][short_window:], 1, -1)
    df['Position'] = df['Signal'].shift(1)
    df.dropna(inplace=True)

    trades = []
    equity = [100000]  # starting capital
    position = 0
    for i in range(len(df)):
        if df['Position'].iloc[i] == 1 and position == 0:
            position = df['close'].iloc[i]
        elif df['Position'].iloc[i] == -1 and position != 0:
            pnl = df['close'].iloc[i] - position
            trades.append(pnl)
            equity.append(equity[-1] + pnl)
            position = 0
        else:
            equity.append(equity[-1])
    trades_df = pd.DataFrame({'PnL': trades})
    equity_curve = pd.Series(equity)
    return trades_df, equity_curve

def process_file(input_file, output_file):
    xls = pd.ExcelFile(input_file)
    results = []
    for sheet in xls.sheet_names:
        df = pd.read_excel(input_file, sheet_name=sheet)
        trades, equity_curve = moving_average_strategy(df)
        total_pnl, sharpe, calmar, accuracy, max_dd = calculate_metrics(trades, equity_curve)
        results.append([sheet, total_pnl, sharpe, calmar, accuracy, max_dd])
    output_df = pd.DataFrame(results, columns=['Stock', 'Total_PnL', 'Sharpe_Ratio', 'Calmar_Ratio', 'Accuracy(%)', 'Max_Drawdown'])
    output_df.to_csv(output_file, index=False)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Trading Strategy Evaluation")
    parser.add_argument("input_file", help="Path to test_data.xlsx")
    parser.add_argument("output_file", help="Path to output CSV file")
    args = parser.parse_args()
    process_file(args.input_file, args.output_file)
