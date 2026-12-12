# Final blend: training error vs test error, one month ahead

Blend = average of lgbm+sarimax, catboost+sarimax, xgb+sarimax and a plain random forest. For test month T the models are trained on every month from January to T-1.

rmse_log_normal is the models' own loss (root mean squared error of log price, rows within 0.5x-2x of the prediction). mdape / mape are % errors. mape_normal ignores entry-error rows.

| test month | train rows | rmse_log TRAIN | rmse_log TEST | MdAPE TRAIN | MdAPE TEST | MAPE(normal) TRAIN | MAPE(normal) TEST | MAPE(all) TEST | within 5% TEST | entry-error rows TEST |
|---|---|---|---|---|---|---|---|---|---|---|
| May | 18847 | 0.0194 | 0.0206 | 0.94 | 1.24 | 1.18 | 1.54 | 4.10 | 96.7% | 1.26% |
| Jun | 23696 | 0.0181 | 0.0305 | 0.95 | 1.82 | 1.17 | 2.31 | 4.31 | 89.2% | 1.32% |
| Jul | 28412 | 0.0174 | 0.0274 | 1.00 | 1.96 | 1.23 | 2.24 | 4.40 | 92.6% | 1.32% |
| Aug | 33258 | 0.0167 | 0.0349 | 0.97 | 2.39 | 1.20 | 2.79 | 5.23 | 84.6% | 1.43% |
| Sep | 37948 | 0.0172 | 0.0201 | 1.06 | 1.27 | 1.30 | 1.54 | 3.60 | 97.2% | 1.37% |
| Oct | 42553 | 0.0172 | 0.0203 | 1.08 | 1.26 | 1.31 | 1.54 | 4.55 | 96.1% | 1.65% |
| **mean** | | 0.0177 | 0.0256 | 1.00 | 1.65 | 1.23 | 1.99 | 4.36 | 92.7% | 1.39% |
