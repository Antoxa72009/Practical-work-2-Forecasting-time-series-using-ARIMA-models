% Очистити середовище
clear; clc; close all;

% Створюємо часовий ряд (місячні дані за 10 років)
n = 120;
t = (1:n)';

% Генеруємо тренд + сезонність + шум
trend = 0.5*t; % повільний тренд
season = 20*sin(2*pi*t/12); % сезонність з періодом 12
noise = 10*randn(n,1); % випадковий шум
y = 100 + trend + season + noise;

% Візуалізація
figure;
plot(t, y, 'LineWidth',1.5);
title('Вихідний часовий ряд');
xlabel('Місяці');
ylabel('Рівень показника');
grid on;

% Перевірка на стаціонарність: тест Дікі–Фуллера
[h,pValue,stat,cValue] = adftest(y);
fprintf('ADF-test: h=%d, p=%.4f\n', h, pValue);

% ACF та PACF
figure;
subplot(2,1,1);
autocorr(y);
title('Автокореляційна функція (ACF)');
subplot(2,1,2);
parcorr(y);
title('Часткова автокореляційна функція (PACF)');

% Логарифмування (зменшення варіації)
y_log = log(y - min(y) + 1); % щоб уникнути log(0)

% Різниця з лагом 1 (усунення тренду)
dy1 = diff(y_log,1);

% Різниця з лагом 12 (усунення сезонності)
dy12 = diff(dy1,12);

% Перевіримо знову ACF/PACF
figure;
subplot(2,1,1);
autocorr(dy12);
title('ACF після диференціювання (lag=1,12)');
subplot(2,1,2);
parcorr(dy12);
title('PACF після диференціювання');

Mdl = arima('Constant',NaN,...
            'ARLags',1,'D',1,'MALags',1,...
            'Seasonality',12,...
            'SARLags',1,'SMALags',1);

% Оцінюємо параметри за методом максимальної правдоподібності
EstMdl = estimate(Mdl, y_log, 'Display','params');

% Вивід результатів
disp(EstMdl);

% Отримаємо залишки
res = infer(EstMdl, y_log);

% Тест Ljung–Box
[hLB,pLB] = lbqtest(res, 'Lags', [12,24]);
fprintf('Ljung-Box test: h=%d, p=%.4f\n', hLB, pLB);

% Графіки залишків
figure;
subplot(3,1,1);
plot(res); title('Залишки моделі');
subplot(3,1,2);
autocorr(res);
title('ACF залишків');
subplot(3,1,3);
qqplot(res);
title('QQ-графік залишків');

k = 10; % 10 періодів уперед
[yF, yMSE] = forecast(EstMdl, k, 'Y0', y_log);

% 95% довірчі інтервали
ciLo = yF - 1.96*sqrt(yMSE);
ciHi = yF + 1.96*sqrt(yMSE);

% Повертаємося з лог-шкали
yF = exp(yF) + min(y) - 1;
ciLo = exp(ciLo) + min(y) - 1;
ciHi = exp(ciHi) + min(y) - 1;

% Побудова графіка
figure;
tF = (n+1:n+k)';
plot(t, y, 'b', 'LineWidth',1.5); hold on;
plot(tF, yF, 'r--', 'LineWidth',2);
fill([tF; flipud(tF)], [ciLo; flipud(ciHi)], [1 0.8 0.8], 'EdgeColor','none');
legend('Фактичні дані','Прогноз','95% довірчий інтервал');
xlabel('Місяці'); ylabel('Показник');
title('Прогноз ARIMA(1,1,1)(1,1,1)[12] на 10 періодів');
grid on;