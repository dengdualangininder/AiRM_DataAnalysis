import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np
from scipy import stats
from statsmodels.tsa.arima.model import ARIMA
from sklearn.preprocessing import MinMaxScaler
import os
import re
import atexit

def setup_logger(prefix):
    """回傳一個 log 函式，會同時 print 並寫入 {prefix}_analysis_result.txt"""
    filename = f"{prefix}_analysis_result.txt"
    f = open(filename, 'w', encoding='utf-8')
    atexit.register(f.close)
    def log(*args, **kwargs):
        text = " ".join(str(a) for a in args)
        end = kwargs.get('end', '\n')
        print(text, end=end)
        f.write(text + end)
    return log

def analyze_std_distribution_and_set_threshold(
    amt_stats,
    percentile=75,
    analysis_name="整體",
    log=print
):
    log("\n" + "="*60)
    log(f"{analysis_name}帳號標準差分布分析與動態閾值設定")
    log("="*60)

    std_values = amt_stats['std']

    # 1. 基本統計描述
    log("\n1. 基本統計摘要:")
    log(f"   - 帳號總數: {len(std_values):,}")
    log(f"   - 最小值: {std_values.min():.2f}")
    log(f"   - 最大值: {std_values.max():.2f}")
    log(f"   - 平均值: {std_values.mean():.2f}")
    log(f"   - 中位數: {std_values.median():.2f}")
    log(f"   - 標準差: {std_values.std():.2f}")

    # 2. 百分位數分析
    percentiles = [10, 20, 25, 50, 75, 85, 90, 95, 99]
    log("\n2. 百分位數分析:")
    percentile_values = {}
    for p in percentiles:
        val = std_values.quantile(p / 100)
        percentile_values[p] = val
        log(f"   - {p:2d}百分位數: {val:8.2f}")

    # 3. 分布形狀分析
    skewness = stats.skew(std_values)
    kurtosis = stats.kurtosis(std_values)
    skew_desc = (
        "(高度右偏)" if skewness > 2 else
        "(中度右偏)" if skewness > 1 else
        "(略右偏)" if skewness > 0.5 else
        "(接近對稱)" if abs(skewness) <= 0.5 else
        "(左偏)"
    )
    kurt_desc = (
        "(高峰分布)" if kurtosis > 3 else
        "(平峰分布)" if abs(kurtosis) > 3 else
        "(接近正態)"
    )
    log("\n3. 分布形狀分析:")
    log(f"   - 偏度 (Skewness): {skewness:.2f} {skew_desc}")
    log(f"   - 峰度 (Kurtosis): {kurtosis:.2f} {kurt_desc}")

    # 4. 使用指定百分位數作為閾值
    recommended_threshold = percentile_values[percentile]
    count_stable = (std_values <= recommended_threshold).sum()
    percentage_stable = count_stable / len(std_values) * 100

    log("\n4. 閾值設定:")
    log(f"   - 選用閾值: {percentile}百分位數 = {recommended_threshold:.2f}")
    log(f"   - 篩選結果: {count_stable:,}個帳號 ({percentage_stable:.1f}%)")

    return recommended_threshold

def analyze_frequent_transactions(csv_path: str):
    """
    分析交易明細，找出每個月都有的經常性交易，並建立模型預測。
    分別分析「經常性」vs「非經常性」帳號，對經常性帳號使用更嚴格的閾值。
    """
    # 擷取流水號前綴
    basename = os.path.basename(csv_path)
    m = re.match(r'(\d+).*?(台幣|外幣)\.csv$', basename)
    prefix = (m.group(1) + m.group(2)) if m else 'unknown'

    # 建立 log 物件
    log = setup_logger(prefix)

    # 讀取數據
    df = pd.read_csv(csv_path)
    log("\n--- 原始資料框前5行 ---")
    log(df.head().to_string(index=False))

    # 時間欄位處理
    df['TXDATE'] = pd.to_datetime(df['TXDATE'])
    df = df.sort_values(['PAYEEACCOUNTNO', 'TXDATE']).reset_index(drop=True)
    df['year_month'] = df['TXDATE'].dt.to_period('M')

    # 計算每帳號出現月數
    monthly_count = (
        df.groupby('PAYEEACCOUNTNO')['year_month']
          .nunique()
          .reset_index()
          .sort_values('year_month', ascending=False)
    )
    total_months = df['year_month'].nunique()
    log(f"\n數據涵蓋的總月數: {total_months}")
    log("\nmonthly_count 前5行:")
    log(monthly_count.head().to_string(index=False))

    # 經常性帳號 (至少 50% 月份有交易)
    threshold_months = total_months * 0.5
    regular_accounts = monthly_count[
        monthly_count['year_month'] >= threshold_months
    ]['PAYEEACCOUNTNO'].tolist()
    log(f"\n在 {total_months} 個月中，有 {len(regular_accounts)} 個帳號交易月數 ≥ {threshold_months:.0f}")

    # 計算金額統計
    amt_stats = (
        df.groupby('PAYEEACCOUNTNO')['TXAMT']
          .agg(['count', 'mean', 'std'])
          .reset_index()
    )
    amt_stats['std'] = amt_stats['std'].fillna(0)
    log("\n--- amt_stats 前5行 ---")
    log(amt_stats.head().to_string(index=False))

    # 分組
    regular_amt = amt_stats[amt_stats['PAYEEACCOUNTNO'].isin(regular_accounts)].copy()
    irregular_amt = amt_stats[~amt_stats['PAYEEACCOUNTNO'].isin(regular_accounts)].copy()
    log(f"\n經常性帳號數: {len(regular_amt)}, 非經常性帳號數: {len(irregular_amt)}")

    # 第二階段：經常性帳號 20 百分位閾值
    reg_thresh = analyze_std_distribution_and_set_threshold(
        regular_amt, percentile=20, analysis_name="經常性", log=log
    )

    stable_regular = regular_amt[regular_amt['std'] <= reg_thresh].copy()
    log(f"\n高度穩定經常性帳號數: {len(stable_regular)} (閾值: {reg_thresh:.2f})")
    log(stable_regular.head().to_string(index=False))

    # 準備模型資料
    df_reg = df[df['PAYEEACCOUNTNO'].isin(regular_accounts)].copy()
    df_reg['day'] = df_reg['TXDATE'].dt.day
    df_reg['weekday'] = df_reg['TXDATE'].dt.dayofweek
    df_reg['month'] = df_reg['TXDATE'].dt.month
    df_reg['quarter'] = df_reg['TXDATE'].dt.quarter
    df_reg['days_since_last'] = df_reg.groupby('PAYEEACCOUNTNO')['TXDATE'].diff().dt.days.fillna(0)
    df_reg['prev_amt'] = df_reg.groupby('PAYEEACCOUNTNO')['TXAMT'].shift(1).fillna(0)
    df_reg['roll_mean'] = (
        df_reg.groupby('PAYEEACCOUNTNO')['TXAMT']
              .transform(lambda x: x.rolling(3, 1).mean().shift(1))
              .fillna(0)
    )
    df_reg['roll_std'] = (
        df_reg.groupby('PAYEEACCOUNTNO')['TXAMT']
              .transform(lambda x: x.rolling(3, 1).std().shift(1))
              .fillna(0)
    )
    df_reg['next_days'] = (
        df_reg.groupby('PAYEEACCOUNTNO')['TXDATE'].shift(-1) - df_reg['TXDATE']
    ).dt.days.fillna(0)
    df_reg['next_amt'] = df_reg.groupby('PAYEEACCOUNTNO')['TXAMT'].shift(-1).fillna(0)

    df_model = df_reg[df_reg['next_days'] > 0].copy()
    features = ['day', 'weekday', 'month', 'quarter',
                'days_since_last', 'prev_amt', 'roll_mean', 'roll_std']

    if df_model.empty:
        log("無足夠資料訓練模型")
        return {
            "date_model": None,
            "amt_model": None,
            "df_model": None,
            "features": features,
            "regular_accounts": regular_accounts,
            "arima_fit": None,
            "scaler": None,
            "stable_regular": None
        }

    # 示範第一個穩定帳號
    acct = stable_regular['PAYEEACCOUNTNO'].iloc[0]
    data_acct = df_model[df_model['PAYEEACCOUNTNO'] == acct].copy()
    if len(data_acct) < 5:
        log(f"帳號 {acct} 資料量不足")
        return {
            "date_model": None,
            "amt_model": None,
            "df_model": None,
            "features": features,
            "regular_accounts": regular_accounts,
            "arima_fit": None,
            "scaler": None,
            "stable_regular": None
        }

    X = data_acct[features]
    y_days = data_acct['next_days']
    y_amt = data_acct['next_amt']

    X_train, X_test, yd_train, yd_test, ya_train, ya_test = train_test_split(
        X, y_days, y_amt, test_size=0.2, random_state=42
    )

    # ARIMA
    ts = data_acct.groupby('TXDATE')['TXAMT'].sum()
    scaler = MinMaxScaler()
    ts_scaled = scaler.fit_transform(ts.values.reshape(-1, 1))
    split = int(len(ts_scaled) * 0.8)
    train_ts, test_ts = ts_scaled[:split], ts_scaled[split:]
    try:
        arima_fit = ARIMA(train_ts, order=(5, 1, 0)).fit()
    except Exception as e:
        log("ARIMA 訓練失敗:", e)
        arima_fit = None

    # RandomForest
    date_model = RandomForestRegressor(n_estimators=100, random_state=42)
    amt_model = RandomForestRegressor(n_estimators=100, random_state=42)
    date_model.fit(X_train, yd_train)
    amt_model.fit(X_train, ya_train)

    # 評估
    yd_pred = date_model.predict(X_test)
    ya_pred = amt_model.predict(X_test)
    log(f"\n日期預測 MAE={(mean_absolute_error(yd_test, yd_pred)):.2f}, "
        f"RMSE={(mean_squared_error(yd_test, yd_pred, squared=False)):.2f}")
    log(f"金額預測 MAE={(mean_absolute_error(ya_test, ya_pred)):.2f}, "
        f"RMSE={(mean_squared_error(ya_test, ya_pred, squared=False)):.2f}")

    return {
        "date_model": date_model,
        "amt_model": amt_model,
        "df_model": df_model,
        "features": features,
        "regular_accounts": regular_accounts,
        "arima_fit": arima_fit,
        "scaler": scaler,
        "stable_regular": stable_regular
    }

def predict_next_transaction(
    account_no: str,
    latest_data: pd.Series,
    date_model,
    amount_model,
    features: list,
    df_model: pd.DataFrame,
    scaler=None,
    arima_fit=None
):
    """預測下一次交易日期與金額"""
    X_in = latest_data[features].to_frame().T
    pred_days = date_model.predict(X_in)[0]
    tx_amounts = df_model[df_model['PAYEEACCOUNTNO'] == account_no]['TXAMT']
    if tx_amounts.nunique() == 1:
        pred_amt = tx_amounts.iloc[0]
    else:
        pred_amt = amount_model.predict(X_in)[0]
    pred_date = latest_data['TXDATE'] + pd.Timedelta(days=int(round(pred_days)))
    arima_amt = None
    if arima_fit is not None and scaler is not None:
        arima_pred = arima_fit.forecast(steps=1)[0]
        arima_amt = scaler.inverse_transform([[arima_pred]])[0][0]
    return pred_date, pred_amt, arima_amt

if __name__ == "__main__":
    result = analyze_frequent_transactions()
    if result and result[0] is not None:
        date_model, amt_model, df_model, features, regular_accounts, arima_fit, scaler = result
        if regular_accounts:
            acct = regular_accounts[0]
            latest = df_model[df_model['PAYEEACCOUNTNO'] == acct].iloc[-1]
            pd_date, pd_amt, pd_arima = predict_next_transaction(
                acct, latest, date_model, amt_model, features, df_model, scaler, arima_fit
            )
            # log 物件已註冊於文件開頭，可直接 print
            print(f"\n示例預測: 帳號 {acct} 下一次日期 {pd_date.strftime('%Y-%m-%d')}，金額 {pd_amt:.2f}")
            if pd_arima is not None:
                print(f"ARIMA 預測金額: {pd_arima:.2f}")
            else:
                print("ARIMA 無預測結果")
