import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import yfinance as yf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
import warnings
warnings.filterwarnings('ignore')

def load_stock_data(symbol, period='2y', interval='1d'):
    """
    加载股票数据
    """
    try:
        print(f"正在从Yahoo Finance下载 {symbol} 的数据...")
        # 使用更具体的参数
        stock_data = yf.download(
            tickers=symbol,
            period=period,
            interval=interval,
            group_by='ticker',
            auto_adjust=True,
            prepost=True
        )
        
        if stock_data.empty:
            # 尝试使用更长的时间段
            print("尝试使用更长的时间段...")
            stock_data = yf.download(
                tickers=symbol,
                period='5y',  # 增加到5年
                interval=interval,
                group_by='ticker',
                auto_adjust=True,
                prepost=True
            )
        
        if stock_data.empty:
            raise ValueError(f"无法获取 {symbol} 的数据，请检查股票代码是否正确")
        
        print(f"成功获取 {len(stock_data)} 条数据")
        return stock_data
    except Exception as e:
        print(f"下载股票数据时出错: {e}")
        # 如果下载失败，生成更现实的模拟数据用于演示
        print("使用更现实的模拟数据进行演示...")
        dates = pd.date_range(start='2020-01-01', end='2024-01-01', freq='D')
        # 生成更真实的股价序列，包含更多随机性和波动
        np.random.seed(42)  # 设置随机种子以获得可重现的结果
        returns = np.random.normal(0.0005, 0.02, len(dates))  # 日收益率，均值0.0005，标准差0.02
        prices = 100 * np.exp(np.cumsum(returns))  # 几何布朗运动模型
        
        df = pd.DataFrame(index=dates)
        df['Close'] = prices
        # 添加随机噪声来生成其他列
        df['Open'] = df['Close'] * np.exp(np.random.normal(0, 0.005, len(df)))
        df['High'] = df[['Open', 'Close']].max(axis=1) * np.exp(abs(np.random.normal(0, 0.005, len(df))))
        df['Low'] = df[['Open', 'Close']].min(axis=1) * np.exp(-abs(np.random.normal(0, 0.005, len(df))))
        df['Volume'] = np.random.randint(1000000, 10000000, size=len(df))
        
        # 确保OHLC关系合理
        df['Open'] = np.clip(df['Open'], df['Low'], df['High'])
        df['Close'] = np.clip(df['Close'], df['Low'], df['High'])
        
        return df

def prepare_data(data, look_back=60):
    """
    准备训练数据
    """
    # 只使用收盘价
    close_prices = data['Close'].values.reshape(-1, 1)

    # 检查数据量是否足够
    if len(close_prices) < look_back:
        raise ValueError(f"数据量不足，至少需要 {look_back} 个数据点，当前只有 {len(close_prices)} 个")

    # 数据标准化
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(close_prices)

    # 创建训练数据集
    X, y = [], []
    for i in range(look_back, len(scaled_data)):
        X.append(scaled_data[i-look_back:i, 0])
        y.append(scaled_data[i, 0])

    X, y = np.array(X), np.array(y)
    X = np.reshape(X, (X.shape[0], X.shape[1], 1))

    return X, y, scaler

def build_lstm_model(input_shape):
    """
    构建LSTM模型
    """
    model = Sequential()
    model.add(LSTM(units=50, return_sequences=True, input_shape=input_shape))
    model.add(Dropout(0.2))

    model.add(LSTM(units=50, return_sequences=True))
    model.add(Dropout(0.2))

    model.add(LSTM(units=50))
    model.add(Dropout(0.2))

    model.add(Dense(units=1))

    model.compile(optimizer='adam', loss='mean_squared_error')
    return model

def train_model(model, X_train, y_train, epochs=50, batch_size=32):
    """
    训练模型
    """
    model.fit(X_train, y_train, epochs=epochs, batch_size=batch_size, verbose=1)
    return model

def predict_stock_price(model, last_sequence, scaler, look_back=60):
    """
    预测未来几天的股价
    """
    predictions = []
    current_sequence = last_sequence.copy()

    for _ in range(7):  # 预测未来7天
        next_pred = model.predict(current_sequence.reshape(1, look_back, 1), verbose=0)
        predictions.append(next_pred[0, 0])

        # 更新序列，移除第一个元素，添加新的预测值
        current_sequence = np.append(current_sequence[1:], next_pred[0, 0])

    # 反标准化
    predictions = np.array(predictions).reshape(-1, 1)
    predictions = scaler.inverse_transform(predictions)

    return predictions

def main():
    # 股票代码 (例如: AAPL - 苹果公司)
    stock_symbol = "AAPL"

    try:
        print(f"正在加载 {stock_symbol} 的股票数据...")
        stock_data = load_stock_data(stock_symbol)

        print("准备数据...")
        look_back = 60  # 使用过去60天的数据预测下一天
        X, y, scaler = prepare_data(stock_data, look_back)

        # 分割训练和测试数据
        split_index = int(len(X) * 0.8)
        if split_index == 0:
            raise ValueError("数据集太小，无法分割训练和测试集")
            
        X_train, X_test = X[:split_index], X[split_index:]
        y_train, y_test = y[:split_index], y[split_index:]

        print(f"训练集大小: {X_train.shape}, 测试集大小: {X_test.shape}")

        print("构建LSTM模型...")
        model = build_lstm_model((X_train.shape[1], 1))

        print("训练模型...")
        model = train_model(model, X_train, y_train)

        # 进行预测
        print("进行预测...")
        train_predict = model.predict(X_train, verbose=0)
        test_predict = model.predict(X_test, verbose=0)

        # 反标准化预测结果
        train_predict = scaler.inverse_transform(train_predict)
        test_predict = scaler.inverse_transform(test_predict)
        y_train_actual = scaler.inverse_transform(y_train.reshape(-1, 1))
        y_test_actual = scaler.inverse_transform(y_test.reshape(-1, 1))

        # 计算误差
        train_rmse = np.sqrt(mean_squared_error(y_train_actual, train_predict))
        test_rmse = np.sqrt(mean_squared_error(y_test_actual, test_predict))
        train_mae = mean_absolute_error(y_train_actual, train_predict)
        test_mae = mean_absolute_error(y_test_actual, test_predict)

        print(f"训练集RMSE: {train_rmse:.2f}")
        print(f"测试集RMSE: {test_rmse:.2f}")
        print(f"训练集MAE:  {train_mae:.2f}")
        print(f"测试集MAE:  {test_mae:.2f}")

        # 预测未来7天
        if len(X_test) > 0:
            last_sequence = X_test[-1]  # 获取最后的序列
            future_predictions = predict_stock_price(model, last_sequence, scaler, look_back)

            print("\n未来7天股价预测:")
            for i, pred in enumerate(future_predictions, 1):
                print(f"第{i}天预测价格: ${pred[0]:.2f}")

            # 可视化结果
            print("生成可视化图表...")
            plt.figure(figsize=(14, 8))

            # 创建时间轴
            train_dates = stock_data.index[look_back:look_back+len(train_predict)]
            test_dates = stock_data.index[look_back+len(train_predict):look_back+len(train_predict)+len(test_predict)]

            # 绘制实际价格
            plt.plot(stock_data.index, stock_data['Close'], label='实际价格', color='black')

            # 绘制训练预测
            plt.plot(train_dates, train_predict.flatten(), label='训练预测', color='blue')

            # 绘制测试预测
            plt.plot(test_dates, test_predict.flatten(), label='测试预测', color='red')

            # 预测未来的日期
            last_date = stock_data.index[-1]
            future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=7)
            plt.plot(future_dates, future_predictions.flatten(), label='未来预测', color='green', linestyle='--')

            plt.title(f'{stock_symbol} 股票价格预测')
            plt.xlabel('日期')
            plt.ylabel('价格 ($)')
            plt.legend()
            plt.xticks(rotation=45)
            plt.tight_layout()
            plt.show()
        else:
            print("测试集为空，无法进行预测")
            
        print("\n注意：此预测仅用于演示目的。股票市场受多种复杂因素影响，")
        print("包括经济指标、公司业绩、市场情绪等，机器学习模型的预测")
        print("结果不应作为投资决策的唯一依据。")
    except Exception as e:
        print(f"程序执行出错: {e}")
        print("请检查以下可能的问题:")
        print("1. 网络连接是否正常（需要下载股票数据）")
        print("2. 是否已安装所需的库: yfinance, tensorflow, scikit-learn, pandas, numpy, matplotlib")
        print("3. 股票代码是否正确")

if __name__ == "__main__":
    main()