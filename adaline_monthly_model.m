%% ADALINE MODEL FOR MONTHLY ELECTRICITY CONSUMPTION PREDICTION
% Compatible with historic_demand_year_2024.csv

clear; clc; close all;
rng(42);

%% ===================== 1. LOAD DATA =====================
disp('STEP 1: Loading dataset...');

data = readtable('historic_demand_2009_2024.csv');

% Convert date safely
data.settlement_date = datetime(data.settlement_date,'InputFormat','yyyy-MM-dd');
data.year  = year(data.settlement_date);
data.month = month(data.settlement_date);

%% ===================== 2. MONTHLY AGGREGATION =====================
disp('STEP 2: Aggregating half-hourly data to monthly consumption...');

[uniqYM,~,idx] = unique([data.year,data.month],'rows','stable');
nMonths = size(uniqYM,1);

monthly = table();
monthly.year = uniqYM(:,1);
monthly.month = uniqYM(:,2);
monthly.consumption_MWh = zeros(nMonths,1);

for i = 1:nMonths
    mask = idx == i;
    % MW × 0.5 hr = MWh
    monthly.consumption_MWh(i) = sum(data.england_wales_demand(mask)) * 0.5;
end

monthly.date = datetime(monthly.year, monthly.month, 1);

disp('Monthly data created:');
disp(monthly);

%% ===================== 3. FEATURE ENGINEERING =====================
disp('STEP 3: Creating ADALINE features...');

y = monthly.consumption_MWh(2:end);   % Next month target
N = length(y);

X = zeros(N,7);

for i = 1:N
    % Lag features
    X(i,1) = monthly.consumption_MWh(i);                  % Lag 1
    X(i,2) = i>1  * monthly.consumption_MWh(max(i-1,1));  % Lag 2
    X(i,3) = i>11 * monthly.consumption_MWh(max(i-11,1)); % Lag 12
    
    % Seasonal encoding
    m = monthly.month(i+1);
    X(i,4) = sin(2*pi*m/12);
    X(i,5) = cos(2*pi*m/12);
    
    % Trend and year
    X(i,6) = i;
    X(i,7) = monthly.year(i+1);
end

% Handle missing values
for c = 1:size(X,2)
    X(isnan(X(:,c)),c) = mean(X(~isnan(X(:,c)),c));
end

%% ===================== 4. TRAIN–TEST SPLIT =====================
disp('STEP 4: Splitting data...');

nTrain = floor(0.8*N);

X_train = X(1:nTrain,:);
y_train = y(1:nTrain);

X_test  = X(nTrain+1:end,:);
y_test  = y(nTrain+1:end);

%% ===================== 5. NORMALIZATION =====================
disp('STEP 5: Normalizing data...');

X_mu = mean(X_train);
X_sd = std(X_train);
X_sd(X_sd==0) = 1;

Xtr = (X_train - X_mu)./X_sd;
Xts = (X_test  - X_mu)./X_sd;

y_mu = mean(y_train);
y_sd = std(y_train);
if y_sd == 0, y_sd = 1; end

ytr = (y_train - y_mu)/y_sd;

%% ===================== 6. ADALINE TRAINING =====================
disp('STEP 6: Training ADALINE model...');

epochs = 1000;
lr = 0.005;

W = randn(size(Xtr,2),1) * 0.01;
b = 0;

Xtr_aug = [ones(size(Xtr,1),1) Xtr];

for ep = 1:epochs
    y_hat = Xtr_aug * [b; W];
    err = ytr - y_hat;
    
    % LMS update (batch)
    W = W + lr * (Xtr * err) / size(Xtr,1);
    b = b + lr * mean(err);
end

disp('Training completed.');

disp('STEP 7: Making predictions...');

Xts_aug = [ones(size(Xts,1),1) Xts];
y_pred_norm = Xts_aug * [b; W];
y_pred = y_pred_norm * y_sd + y_mu;

%% ===================== 8. PERFORMANCE METRICS =====================
disp('STEP 8: Evaluating performance...');

rmse = sqrt(mean((y_test - y_pred).^2));
mape = mean(abs((y_test - y_pred)./y_test))*100;

fprintf('RMSE : %.2f MWh\n', rmse);
fprintf('MAPE : %.2f %%\n', mape);

%% ===================== 9. VISUALIZATION =====================
disp('STEP 9: Plotting results...');

test_dates = monthly.date(nTrain+2:end);

figure;
plot(test_dates, y_test,'b','LineWidth',1.5);
hold on;
plot(test_dates, y_pred,'r--','LineWidth',1.5);
legend('Actual','Predicted','Location','best');
xlabel('Date');
ylabel('Monthly Consumption (MWh)');
title('ADALINE Monthly Electricity Consumption Prediction');
grid on;
datetick('x','yyyy-mm','keeplimits');

%% ===================== 10. SAVE MODEL =====================
disp('STEP 10: Saving model...');

adaline_model.weights = W;
adaline_model.bias = b;
adaline_model.X_mean = X_mu;
adaline_model.X_std = X_sd;
adaline_model.y_mean = y_mu;
adaline_model.y_std = y_sd;
adaline_model.features = {'Lag1','Lag2','LagYear','SinMonth','CosMonth','Trend','Year'};

save('adaline_monthly_model.mat','adaline_model');

disp('Model saved as adaline_monthly_model.mat');
disp('=== PROCESS COMPLETED SUCCESSFULLY ===');