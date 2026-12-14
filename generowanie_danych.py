import gc
import time
import numpy as np
import funkcje



### Zapis danych do tabel 1, 2

S0 = 100
strike = 100
volatility = 0.125
risk_free_rate = 0.05
time_to_maturity = 1

Bs = np.array([115, 105]) # p ~ 0.25, 0.5

n = 1
M = 50000
reps = 1000

strats = 10
simulation_methods = ['CMC', 'SE', 'AE']
control_variate_types = ['maturity_brownian_value', 'maturity_asset_value', 'vanilla_option_value']


CMC_estimators_data = np.zeros(reps * 2 * len(Bs)).reshape(reps, 2, len(Bs))
SE_estimators_data = np.zeros(reps * 2 * len(Bs)).reshape(reps, 2, len(Bs))
AE_estimators_data = np.zeros(reps * 3 * len(Bs)).reshape(reps, 3, len(Bs))
CV_estimators_data = np.zeros(reps * 3 * len(Bs) * len(simulation_methods) * len(control_variate_types)).reshape(reps, 3, len(Bs), len(simulation_methods), len(control_variate_types))

b_prices = np.zeros(len(Bs))
for b in range(len(Bs)):
    b_prices[b] = funkcje.terminal_barrier_call_option_price(
        option_barrier = Bs[b],
        option_strike = strike,
        time_to_maturity = time_to_maturity,
        S = S0,
        volatility = volatility,
        risk_free_rate = risk_free_rate
    )

for i in range(reps):
    for b in range(len(Bs)):      
        np.random.seed(i)
        gc.collect()
        t_start = time.perf_counter()
        CMC_estimators_data[i, 0, b] = funkcje.call_option_value_standard_estimator(
            S = funkcje.crude_gbm_simulator(
                S0 = S0,
                volatility = volatility,
                drift = risk_free_rate,
                t = time_to_maturity,
                n = n,
                M = M
            ),
            option_strike = strike,
            option_barrier = Bs[b],
            risk_free_rate = risk_free_rate,
            volatility = volatility,
            time_to_maturity = time_to_maturity,
            method = 'CMC',
            broadie_glasserman_correction = False,
            brownian_bridge_correction = False  
        )
        t_end = time.perf_counter()
        CMC_estimators_data[i, 1, b] = t_end - t_start

        np.random.seed(i)
        gc.collect()
        t_start = time.perf_counter()
        SE_estimators_data[i, 0, b] = funkcje.call_option_value_standard_estimator(
            S = funkcje.stratification_gbm_simulator(
                S0 = S0,
                volatility = volatility,
                drift = risk_free_rate,
                t = time_to_maturity,
                n = n,
                M = M,
                num_of_strats = strats
            ),
            option_strike = strike,
            option_barrier = Bs[b],
            risk_free_rate = risk_free_rate,
            volatility = volatility,
            time_to_maturity = time_to_maturity,
            method = 'SE',
            broadie_glasserman_correction = False,
            brownian_bridge_correction = False   
        )
        t_end = time.perf_counter()
        SE_estimators_data[i, 1, b] = t_end - t_start

        np.random.seed(i)
        gc.collect()
        t_start = time.perf_counter()
        AE_estimators_data[i, 0, b], AE_estimators_data[i, 2, b] = funkcje.call_option_value_standard_estimator(
            S = funkcje.antithetic_gbm_simulator(
                S0 = S0,
                volatility = volatility,
                drift = risk_free_rate,
                t = time_to_maturity,
                n = n,
                M = M
            ),
            option_strike = strike,
            option_barrier = Bs[b],
            risk_free_rate = risk_free_rate,
            volatility = volatility,
            time_to_maturity = time_to_maturity,
            method = 'AE',
            broadie_glasserman_correction = False,
            brownian_bridge_correction = False   
        )
        t_end = time.perf_counter()
        AE_estimators_data[i, 1, b] = t_end - t_start

        for k, method in enumerate(simulation_methods):
            for v, cv_type in enumerate(control_variate_types):
                np.random.seed(i)
                gc.collect()
                t_start = time.perf_counter()
                CV_estimators_data[i, 0, b, k, v], CV_estimators_data[i, 2, b, k, v] = funkcje.call_option_value_control_variate_estimator(
                    S0 = S0,
                    volatility = volatility,
                    option_strike = strike,
                    option_barrier = Bs[b],
                    risk_free_rate = risk_free_rate,
                    time_to_maturity = time_to_maturity,
                    n = n,
                    M = M,
                    simulation_method = method,
                    num_of_strats = strats,
                    control_variate_type = cv_type,
                    broadie_glasserman_correction = False,
                    brownian_bridge_correction = False           
                )
                t_end = time.perf_counter()
                CV_estimators_data[i, 1, b, k, v] = t_end - t_start



CMC_final_data = np.zeros(len(Bs) * 7).reshape(len(Bs), 7)
SE_final_data = np.zeros(len(Bs) * 7).reshape(len(Bs), 7)
AE_final_data = np.zeros(len(Bs) * 7).reshape(len(Bs), 7)
CV_final_data = np.zeros(len(Bs) * len(control_variate_types) * len(simulation_methods) * 7).reshape(len(Bs), len(simulation_methods), len(control_variate_types), 7)

for b in range(len(Bs)):
    CMC_final_data[b, 0] = np.mean(CMC_estimators_data[:, 0, b])
    CMC_final_data[b, 1] = b_prices[b] - CMC_final_data[b, 0]
    CMC_final_data[b, 2] = np.var(CMC_estimators_data[:, 0, b])
    CMC_final_data[b, 3] = 1
    CMC_final_data[b, 4] = np.mean(CMC_estimators_data[:, 1, b])
    CMC_final_data[b, 5] = CMC_final_data[b, 4] * CMC_final_data[b, 2]
    CMC_final_data[b, 6] = 1

    SE_final_data[b, 0] = np.mean(SE_estimators_data[:, 0, b])
    SE_final_data[b, 1] = b_prices[b] - SE_final_data[b, 0]
    SE_final_data[b, 2] = np.var(SE_estimators_data[:, 0, b])
    SE_final_data[b, 3] = SE_final_data[b, 2] / CMC_final_data[b, 2]
    SE_final_data[b, 4] = np.mean(SE_estimators_data[:, 1, b])
    SE_final_data[b, 5] = SE_final_data[b, 4] * SE_final_data[b, 2]
    SE_final_data[b, 6] = CMC_final_data[b, 5] / SE_final_data[b, 5]

    AE_final_data[b, 0] = np.mean(AE_estimators_data[:, 0, b])
    AE_final_data[b, 1] = b_prices[b] - AE_final_data[b, 0]
    AE_final_data[b, 2] = np.var(AE_estimators_data[:, 0, b])
    AE_final_data[b, 3] = AE_final_data[b, 2] / CMC_final_data[b, 2]
    AE_final_data[b, 4] = np.mean(AE_estimators_data[:, 1, b])
    AE_final_data[b, 5] = AE_final_data[b, 4] * AE_final_data[b, 2]
    AE_final_data[b, 6] = CMC_final_data[b, 5] / AE_final_data[b, 5]

    for m in range(len(simulation_methods)):
        for v in range(len(control_variate_types)):
            CV_final_data[b, m, v, 0] = np.mean(CV_estimators_data[:, 0, b, m, v])
            CV_final_data[b, m, v, 1] = b_prices[b] - CV_final_data[b, m, v, 0]
            CV_final_data[b, m, v, 2] = np.var(CV_estimators_data[:, 0, b, m, v])
            CV_final_data[b, m, v, 3] = CV_final_data[b, m, v, 2] / CMC_final_data[b, 2]
            CV_final_data[b, m, v, 4] = np.mean(CV_estimators_data[:, 1, b, m, v])
            CV_final_data[b, m, v, 5] = CV_final_data[b, m, v, 4] * CV_final_data[b, m, v, 2]
            CV_final_data[b, m, v, 6] = CMC_final_data[b, 5] / CV_final_data[b, m, v, 5]

tabela1_dane = np.vstack((CMC_final_data[0, :], SE_final_data[0, :], AE_final_data[0, :], CV_final_data[0, 0, :, :], CV_final_data[0, 1, :, :], CV_final_data[0, 2, :, :]))
tabela2_dane = np.vstack((CMC_final_data[1, :], SE_final_data[1, :], AE_final_data[1, :], CV_final_data[1, 0, :, :], CV_final_data[1, 1, :, :], CV_final_data[1, 2, :, :]))

np.save("data/tabela1_dane.npy", tabela1_dane)
np.save("data/tabela2_dane.npy", tabela2_dane)



### Zapis danych do tabel 3, 4, 5

S0 = 100
strike = 100
volatility = 0.125
risk_free_rate = 0.05
time_to_maturity = 1

Bs = np.array([120, 110, 105]) # p ~ 0.25, 0.50, 0.75 

n = 250
M = 50000
reps = 250

strats = 10
simulation_methods = ['CMC', 'SE', 'AE']
correction_combinations = [[0, 0], [1, 0], [0, 1]]

CMC_estimators_data = np.zeros(reps * 2 * len(Bs) * len(correction_combinations)).reshape(reps, 2, len(Bs), len(correction_combinations))
SE_estimators_data = np.zeros(reps * 2 * len(Bs) * len(correction_combinations)).reshape(reps, 2, len(Bs), len(correction_combinations))
AE_estimators_data = np.zeros(reps * 3 * len(Bs) * len(correction_combinations)).reshape(reps, 3, len(Bs), len(correction_combinations))
CV_estimators_data = np.zeros(reps * 3 * len(Bs) * len(simulation_methods) * len(correction_combinations)).reshape(reps, 3, len(Bs), len(simulation_methods), len(correction_combinations))

b_prices = np.zeros(len(Bs))
for b in range(len(Bs)):
    b_prices[b] = funkcje.barrier_call_option_price(
        option_barrier = Bs[b],
        option_strike = strike,
        time_to_maturity = time_to_maturity,
        S = S0,
        volatility = volatility,
        risk_free_rate = risk_free_rate
    )

for i in range(reps):
    for b in range(len(Bs)):
        for j in range(len(correction_combinations)):
            
            np.random.seed(i)
            gc.collect()
            t_start = time.perf_counter()
            CMC_estimators_data[i, 0, b, j] = funkcje.call_option_value_standard_estimator(
                S = funkcje.crude_gbm_simulator(
                    S0 = S0,
                    volatility = volatility,
                    drift = risk_free_rate,
                    t = time_to_maturity,
                    n = n,
                    M = M
                ),
                option_strike = strike,
                option_barrier = Bs[b],
                risk_free_rate = risk_free_rate,
                volatility = volatility,
                time_to_maturity = time_to_maturity,
                method = 'CMC',
                broadie_glasserman_correction = bool(correction_combinations[j][0]),
                brownian_bridge_correction = bool(correction_combinations[j][1])   
            )
            t_end = time.perf_counter()
            CMC_estimators_data[i, 1, b, j] = t_end - t_start

            np.random.seed(i)
            gc.collect()
            t_start = time.perf_counter()
            SE_estimators_data[i, 0, b, j] = funkcje.call_option_value_standard_estimator(
                S = funkcje.stratification_gbm_simulator(
                    S0 = S0,
                    volatility = volatility,
                    drift = risk_free_rate,
                    t = time_to_maturity,
                    n = n,
                    M = M,
                    num_of_strats = strats
                ),
                option_strike = strike,
                option_barrier = Bs[b],
                risk_free_rate = risk_free_rate,
                volatility = volatility,
                time_to_maturity = time_to_maturity,
                method = 'SE',
                broadie_glasserman_correction = bool(correction_combinations[j][0]),
                brownian_bridge_correction = bool(correction_combinations[j][1])   
            )
            t_end = time.perf_counter()
            SE_estimators_data[i, 1, b, j] = t_end - t_start

            np.random.seed(i)
            gc.collect()
            t_start = time.perf_counter()
            AE_estimators_data[i, 0, b, j], AE_estimators_data[i, 2, b, j] = funkcje.call_option_value_standard_estimator(
                S = funkcje.antithetic_gbm_simulator(
                    S0 = S0,
                    volatility = volatility,
                    drift = risk_free_rate,
                    t = time_to_maturity,
                    n = n,
                    M = M
                ),
                option_strike = strike,
                option_barrier = Bs[b],
                risk_free_rate = risk_free_rate,
                volatility = volatility,
                time_to_maturity = time_to_maturity,
                method = 'AE',
                broadie_glasserman_correction = bool(correction_combinations[j][0]),
                brownian_bridge_correction = bool(correction_combinations[j][1])   
            )
            t_end = time.perf_counter()
            AE_estimators_data[i, 1, b, j] = t_end - t_start

            for k, method in enumerate(simulation_methods):
                np.random.seed(i)
                gc.collect()
                t_start = time.perf_counter()
                CV_estimators_data[i, 0, b, k, j], CV_estimators_data[i, 2, b, k, j] = funkcje.call_option_value_control_variate_estimator(
                    S0 = S0,
                    volatility = volatility,
                    option_strike = strike,
                    option_barrier = Bs[b],
                    risk_free_rate = risk_free_rate,
                    time_to_maturity = time_to_maturity,
                    n = n,
                    M = M,
                    simulation_method = method,
                    num_of_strats = strats,
                    control_variate_type = 'maturity_brownian_value',
                    broadie_glasserman_correction = bool(correction_combinations[j][0]),
                    brownian_bridge_correction = bool(correction_combinations[j][1])           
                )
                t_end = time.perf_counter()
                CV_estimators_data[i, 1, b, k, j] = t_end - t_start



CMC_final_data = np.zeros(len(Bs) * len(correction_combinations) * 7).reshape(len(Bs), len(correction_combinations), 7)
SE_final_data = np.zeros(len(Bs) * len(correction_combinations) * 7).reshape(len(Bs), len(correction_combinations), 7)
AE_final_data = np.zeros(len(Bs) * len(correction_combinations) * 7).reshape(len(Bs), len(correction_combinations), 7)
CV_final_data = np.zeros(len(Bs) * len(correction_combinations) * len(simulation_methods) * 7).reshape(len(Bs), len(simulation_methods), len(correction_combinations), 7)

for b in range(len(Bs)):
    for c in range(len(correction_combinations)):
        CMC_final_data[b, c, 0] = np.mean(CMC_estimators_data[:, 0, b, c])
        CMC_final_data[b, c, 1] = b_prices[b] - CMC_final_data[b, c, 0]
        CMC_final_data[b, c, 2] = np.var(CMC_estimators_data[:, 0, b, c])
        if c == 0:
            CMC_final_data[b, c, 3] = 1
        else:
            CMC_final_data[b, c, 3] = CMC_final_data[b, c, 2] / CMC_final_data[b, 0, 2]
        CMC_final_data[b, c, 4] = np.mean(CMC_estimators_data[:, 1, b, c])
        CMC_final_data[b, c, 5] = CMC_final_data[b, c, 4] * CMC_final_data[b, c, 2]
        if c == 0:
            CMC_final_data[b, c, 6] = 1
        else:
            CMC_final_data[b, c, 6] = CMC_final_data[b, 0, 5] / CMC_final_data[b, c, 5]

        SE_final_data[b, c, 0] = np.mean(SE_estimators_data[:, 0, b, c])
        SE_final_data[b, c, 1] = b_prices[b] - SE_final_data[b, c, 0]
        SE_final_data[b, c, 2] = np.var(SE_estimators_data[:, 0, b, c])
        SE_final_data[b, c, 3] = SE_final_data[b, c, 2] / CMC_final_data[b, 0, 2]
        SE_final_data[b, c, 4] = np.mean(SE_estimators_data[:, 1, b, c])
        SE_final_data[b, c, 5] = SE_final_data[b, c, 4] * SE_final_data[b, c, 2]
        SE_final_data[b, c, 6] = CMC_final_data[b, 0, 5] / SE_final_data[b, c, 5]

        AE_final_data[b, c, 0] = np.mean(AE_estimators_data[:, 0, b, c])
        AE_final_data[b, c, 1] = b_prices[b] - AE_final_data[b, c, 0]
        AE_final_data[b, c, 2] = np.var(AE_estimators_data[:, 0, b, c])
        AE_final_data[b, c, 3] = AE_final_data[b, c, 2] / CMC_final_data[b, 0, 2]
        AE_final_data[b, c, 4] = np.mean(AE_estimators_data[:, 1, b, c])
        AE_final_data[b, c, 5] = AE_final_data[b, c, 4] * AE_final_data[b, c, 2]
        AE_final_data[b, c, 6] = CMC_final_data[b, 0, 5] / AE_final_data[b, c, 5]

        for m in range(len(simulation_methods)):
            CV_final_data[b, m, c, 0] = np.mean(CV_estimators_data[:, 0, b, m, c])
            CV_final_data[b, m, c, 1] = b_prices[b] - CV_final_data[b, m, c, 0]
            CV_final_data[b, m, c, 2] = np.var(CV_estimators_data[:, 0, b, m, c])
            CV_final_data[b, m, c, 3] = CV_final_data[b, m, c, 2] / CMC_final_data[b, 0, 2]
            CV_final_data[b, m, c, 4] = np.mean(CV_estimators_data[:, 1, b, m, c])
            CV_final_data[b, m, c, 5] = CV_final_data[b, m, c, 4] * CV_final_data[b, m, c, 2]
            CV_final_data[b, m, c, 6] = CMC_final_data[b, 0, 5] / CV_final_data[b, m, c, 5]

tabela3_dane = np.vstack((CMC_final_data[0, :, :], SE_final_data[0, :, :], AE_final_data[0, :, :], CV_final_data[0, 0, :, :], CV_final_data[0, 1, :, :], CV_final_data[0, 2, :, :]))
tabela4_dane = np.vstack((CMC_final_data[1, :, :], SE_final_data[1, :, :], AE_final_data[1, :, :], CV_final_data[1, 0, :, :], CV_final_data[1, 1, :, :], CV_final_data[1, 2, :, :]))
tabela5_dane = np.vstack((CMC_final_data[2, :, :], SE_final_data[2, :, :], AE_final_data[2, :, :], CV_final_data[2, 0, :, :], CV_final_data[2, 1, :, :], CV_final_data[2, 2, :, :]))

np.save("data/tabela3_dane.npy", tabela3_dane)
np.save("data/tabela4_dane.npy", tabela4_dane)
np.save("data/tabela5_dane.npy", tabela5_dane)



### Zapis danych do tabeli 6

S0 = 100
B = 110
strike = 100
volatility = 0.125
risk_free_rate = 0.05
time_to_maturity = 1

n = 250
M = 50000
reps = 1000

simulation_methods = ['CMC', 'SE', 'AE']

CMC_estimators_data = np.zeros(reps * 2).reshape(reps, 2)
SE_estimators_data = np.zeros(reps * 2).reshape(reps, 2)
AE_estimators_data = np.zeros(reps * 2).reshape(reps, 2)
CV_estimators_data = np.zeros(reps * 2 * len(simulation_methods)).reshape(reps, 2, len(simulation_methods))

for i in range(reps):       

    np.random.seed(i)
    gc.collect()
    t_start = time.perf_counter()
    CMC_estimators_data[i, 0] = funkcje.longstaff_schwartz_monte_carlo(
        S0 = S0,
        option_strike = strike,
        option_barrier = B,
        risk_free_rate = risk_free_rate,
        volatility = volatility,
        time_to_maturity = time_to_maturity,
        n = n,
        M = M,
        method = 'CMC',
        simulation_method = 'CMC',
        num_of_strats = strats 
    )
    t_end = time.perf_counter()
    CMC_estimators_data[i, 1] = t_end - t_start

    np.random.seed(i)
    gc.collect()
    t_start = time.perf_counter()
    SE_estimators_data[i, 0] = funkcje.longstaff_schwartz_monte_carlo(
        S0 = S0,
        option_strike = strike,
        option_barrier = B,
        risk_free_rate = risk_free_rate,
        volatility = volatility,
        time_to_maturity = time_to_maturity,
        n = n,
        M = M,
        method = 'SE',
        simulation_method = 'SE',
        num_of_strats = strats 
    )
    t_end = time.perf_counter()
    SE_estimators_data[i, 1] = t_end - t_start

    np.random.seed(i)
    gc.collect()
    t_start = time.perf_counter()
    AE_estimators_data[i, 0] = funkcje.longstaff_schwartz_monte_carlo(
        S0 = S0,
        option_strike = strike,
        option_barrier = B,
        risk_free_rate = risk_free_rate,
        volatility = volatility,
        time_to_maturity = time_to_maturity,
        n = n,
        M = M,
        method = 'AE',
        simulation_method = 'AE',
        num_of_strats = strats 
    )
    t_end = time.perf_counter()
    AE_estimators_data[i, 1] = t_end - t_start

    for k, method in enumerate(simulation_methods):
        np.random.seed(i)
        gc.collect()
        t_start = time.perf_counter()
        CV_estimators_data[i, 0, k] = funkcje.longstaff_schwartz_monte_carlo(
            S0 = S0,
            option_strike = strike,
            option_barrier = B,
            risk_free_rate = risk_free_rate,
            volatility = volatility,
            time_to_maturity = time_to_maturity,
            n = n,
            M = M,
            method = 'CVE',
            simulation_method = method,
            num_of_strats = strats 
        )
        t_end = time.perf_counter()
        CV_estimators_data[i, 1, k] = t_end - t_start



CMC_final_data = np.zeros(6)
SE_final_data = np.zeros(6)
AE_final_data = np.zeros(6)
CV_final_data = np.zeros(len(simulation_methods) * 6).reshape(len(simulation_methods), 6)

CMC_final_data[0] = np.mean(CMC_estimators_data[:, 0])
CMC_final_data[1] = np.var(CMC_estimators_data[:, 0])
CMC_final_data[2] = 1
CMC_final_data[3] = np.mean(CMC_estimators_data[:, 1])
CMC_final_data[4] = CMC_final_data[3] * CMC_final_data[1]
CMC_final_data[5] = 1

SE_final_data[0] = np.mean(SE_estimators_data[:, 0])
SE_final_data[1] = np.var(SE_estimators_data[:, 0])
SE_final_data[2] = SE_final_data[1] / CMC_final_data[1]
SE_final_data[3] = np.mean(SE_estimators_data[:, 1])
SE_final_data[4] = SE_final_data[3] * SE_final_data[1]
SE_final_data[5] = CMC_final_data[4] / SE_final_data[4]

AE_final_data[0] = np.mean(AE_estimators_data[:, 0])
AE_final_data[1] = np.var(AE_estimators_data[:, 0])
AE_final_data[2] = AE_final_data[1] / CMC_final_data[1]
AE_final_data[3] = np.mean(AE_estimators_data[:, 1])
AE_final_data[4] = AE_final_data[3] * AE_final_data[1]
AE_final_data[5] = CMC_final_data[4] / AE_final_data[4]

for m in range(len(simulation_methods)):
    CV_final_data[m, 0] = np.mean(CV_estimators_data[:, 0, m])
    CV_final_data[m, 1] = np.var(CV_estimators_data[:, 0, m])
    CV_final_data[m, 2] = CV_final_data[m, 1] / CMC_final_data[1]
    CV_final_data[m, 3] = np.mean(CV_estimators_data[:, 1, m])
    CV_final_data[m, 4] = CV_final_data[m, 3] * CV_final_data[m, 1]
    CV_final_data[m, 5] = CMC_final_data[4] / CV_final_data[m, 4]

tabela6_dane = np.vstack((CMC_final_data, SE_final_data, AE_final_data, CV_final_data))

np.save("data/tabela6_dane.npy", tabela6_dane)



### Zapis danych do wykresów

S0 = 100
B = 115
strike = 100
volatility = 0.125
risk_free_rate = 0.05
time_to_maturity = 1

sigmas = [0.05, 0.075, 0.10, 0.125, 0.15, 0.175, 0.2, 0.225, 0.25]

n = 1
M = 50000
strats = 10
reps = 250

option_values = np.zeros(len(sigmas))
for s in range(len(sigmas)):
    option_values[s] = funkcje.terminal_barrier_call_option_price(
        option_barrier = B,
        option_strike = strike,
        time_to_maturity = time_to_maturity,
        S = S0,
        volatility = sigmas[s],
        risk_free_rate = risk_free_rate
    )

CMC_estimators_data = np.zeros(reps * len(sigmas)).reshape(reps, len(sigmas))
SE_estimators_data = np.zeros(reps * len(sigmas)).reshape(reps, len(sigmas))
AE_estimators_data = np.zeros(reps * 2 * len(sigmas)).reshape(reps, 2, len(sigmas))
CVB_estimators_data = np.zeros(reps * 2 * len(sigmas)).reshape(reps, 2, len(sigmas))

for i in range(reps):
    for j, vol in enumerate(sigmas):

        np.random.seed(i)
        gc.collect()
        CMC_estimators_data[i, j] = funkcje.call_option_value_standard_estimator(
            S = funkcje.crude_gbm_simulator(
                S0 = S0,
                volatility = vol,
                drift = risk_free_rate,
                t = time_to_maturity,
                n = n,
                M = M
            ),
            option_strike = strike,
            option_barrier = B,
            risk_free_rate = risk_free_rate,
            volatility = vol,
            time_to_maturity = time_to_maturity,
            method = 'CMC',
            broadie_glasserman_correction = False,
            brownian_bridge_correction = False   
        )

        np.random.seed(i)
        gc.collect()
        SE_estimators_data[i, j] = funkcje.call_option_value_standard_estimator(
            S = funkcje.stratification_gbm_simulator(
                S0 = S0,
                volatility = vol,
                drift = risk_free_rate,
                t = time_to_maturity,
                n = n,
                M = M,
                num_of_strats = strats
            ),
            option_strike = strike,
            option_barrier = B,
            risk_free_rate = risk_free_rate,
            volatility = vol,
            time_to_maturity = time_to_maturity,
            method = 'SE',
            broadie_glasserman_correction = False,
            brownian_bridge_correction = False   
        )

        np.random.seed(i)
        gc.collect()
        AE_estimators_data[i, 0, j], AE_estimators_data[i, 1, j] = funkcje.call_option_value_standard_estimator(
            S = funkcje.antithetic_gbm_simulator(
                S0 = S0,
                volatility = vol,
                drift = risk_free_rate,
                t = time_to_maturity,
                n = n,
                M = M
            ),
            option_strike = strike,
            option_barrier = B,
            risk_free_rate = risk_free_rate,
            volatility = vol,
            time_to_maturity = time_to_maturity,
            method = 'AE',
            broadie_glasserman_correction = False,
            brownian_bridge_correction = False   
        )

        np.random.seed(i)
        gc.collect()
        CVB_estimators_data[i, 0, j], CVB_estimators_data[i, 1, j] = funkcje.call_option_value_control_variate_estimator(
            S0 = S0,
            volatility = vol,
            option_strike = strike,
            option_barrier = B,
            risk_free_rate = risk_free_rate,
            time_to_maturity = time_to_maturity,
            n = n,
            M = M,
            simulation_method = 'SE',
            num_of_strats = strats,
            control_variate_type = 'maturity_brownian_value',
            broadie_glasserman_correction = False,
            brownian_bridge_correction = False           
        )

wykres1_dane = np.vstack((sigmas, np.var(CMC_estimators_data, axis = 0), np.var(SE_estimators_data, axis = 0), np.var(AE_estimators_data[:, 0, :], axis = 0), np.var(CVB_estimators_data[:, 0, :], axis = 0), np.mean(AE_estimators_data[:, 1, :], axis = 0), np.mean(CVB_estimators_data[:, 1, :], axis = 0), option_values))

np.save("data/wykres1_dane.npy", wykres1_dane)



S0 = 100
B = 115
strike = 100
volatility = 0.125
risk_free_rate = 0.05
time_to_maturity = 1

rs = [0.02, 0.04, 0.06, 0.08, 0.1, 0.12, 0.14]

n = 1
M = 50000
strats = 10
reps = 250

option_values = np.zeros(len(rs))
for s in range(len(rs)):
    option_values[s] = funkcje.terminal_barrier_call_option_price(
        option_barrier = B,
        option_strike = strike,
        time_to_maturity = time_to_maturity,
        S = S0,
        volatility = volatility,
        risk_free_rate = rs[s]
    )

CMC_estimators_data_r = np.zeros(reps * len(rs)).reshape(reps, len(rs))
SE_estimators_data_r = np.zeros(reps * len(rs)).reshape(reps, len(rs))
AE_estimators_data_r = np.zeros(reps * 2 * len(rs)).reshape(reps, 2, len(rs))
CVB_estimators_data_r = np.zeros(reps * 2 * len(rs)).reshape(reps, 2, len(rs))

for i in range(reps):
    for j, r in enumerate(rs):

        np.random.seed(i)
        gc.collect()
        CMC_estimators_data_r[i, j] = funkcje.call_option_value_standard_estimator(
            S = funkcje.crude_gbm_simulator(
                S0 = S0,
                volatility = volatility,
                drift = r,
                t = time_to_maturity,
                n = n,
                M = M
            ),
            option_strike = strike,
            option_barrier = B,
            risk_free_rate = r,
            volatility = volatility,
            time_to_maturity = time_to_maturity,
            method = 'CMC',
            broadie_glasserman_correction = False,
            brownian_bridge_correction = False   
        )


        np.random.seed(i)
        gc.collect()
        SE_estimators_data_r[i, j] = funkcje.call_option_value_standard_estimator(
            S = funkcje.stratification_gbm_simulator(
                S0 = S0,
                volatility = volatility,
                drift = r,
                t = time_to_maturity,
                n = n,
                M = M,
                num_of_strats = strats
            ),
            option_strike = strike,
            option_barrier = B,
            risk_free_rate = r,
            volatility = volatility,
            time_to_maturity = time_to_maturity,
            method = 'SE',
            broadie_glasserman_correction = False,
            brownian_bridge_correction = False   
        )

        np.random.seed(i)
        gc.collect()
        AE_estimators_data_r[i, 0, j], AE_estimators_data_r[i, 1, j] = funkcje.call_option_value_standard_estimator(
            S = funkcje.antithetic_gbm_simulator(
                S0 = S0,
                volatility = volatility,
                drift = r,
                t = time_to_maturity,
                n = n,
                M = M
            ),
            option_strike = strike,
            option_barrier = B,
            risk_free_rate = r,
            volatility = volatility,
            time_to_maturity = time_to_maturity,
            method = 'AE',
            broadie_glasserman_correction = False,
            brownian_bridge_correction = False   
        )

        np.random.seed(i)
        gc.collect()
        CVB_estimators_data_r[i, 0, j], CVB_estimators_data_r[i, 1, j] = funkcje.call_option_value_control_variate_estimator(
            S0 = S0,
            volatility = volatility,
            option_strike = strike,
            option_barrier = B,
            risk_free_rate = r,
            time_to_maturity = time_to_maturity,
            n = n,
            M = M,
            simulation_method = 'SE',
            num_of_strats = strats,
            control_variate_type = 'maturity_brownian_value',
            broadie_glasserman_correction = False,
            brownian_bridge_correction = False           
        )


wykres2_dane = np.vstack((rs, np.var(CMC_estimators_data_r, axis = 0), np.var(SE_estimators_data_r, axis = 0), np.var(AE_estimators_data_r[:, 0, :], axis = 0), np.var(CVB_estimators_data_r[:, 0, :], axis = 0), np.mean(AE_estimators_data_r[:, 1, :], axis = 0), np.mean(CVB_estimators_data_r[:, 1, :], axis = 0), option_values))

np.save("data/wykres2_dane.npy", wykres2_dane)