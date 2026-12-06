from statistics import covariance

import numpy as np
import scipy

### Funkcje ceny opcji

def vanilla_call_option_price(
    option_strike: float,
    time_to_maturity: float,
    S: float,
    volatility: float,
    risk_free_rate: float
):   
    
    d1 = (np.log(S / option_strike) + (risk_free_rate + 1/2 * volatility**2) * time_to_maturity) / (volatility * np.sqrt(time_to_maturity))
    d2 = (np.log(S / option_strike) + (risk_free_rate - 1/2 * volatility**2) * time_to_maturity) / (volatility * np.sqrt(time_to_maturity)) 

    return(
        S * scipy.stats.norm.cdf(d1) -
        option_strike * np.exp(-risk_free_rate * time_to_maturity) * scipy.stats.norm.cdf(d2)
    )



def barrier_call_option_price(
    option_barrier: float,
    option_strike: float,
    time_to_maturity: float,
    S: float,
    volatility: float,
    risk_free_rate: float
):
    
    a = (option_barrier / S) ** (-1 + 2 * risk_free_rate / volatility ** 2)
    b = (option_barrier / S) ** (1 + 2 * risk_free_rate / volatility ** 2)
    
    d1 = (np.log(S / option_strike) + (risk_free_rate + 1/2 * volatility**2) * time_to_maturity) / (volatility * np.sqrt(time_to_maturity))
    d2 = (np.log(S / option_strike) + (risk_free_rate - 1/2 * volatility**2) * time_to_maturity) / (volatility * np.sqrt(time_to_maturity))
    d3 = (np.log(S / option_barrier) + (risk_free_rate + 1/2 * volatility**2) * time_to_maturity) / (volatility * np.sqrt(time_to_maturity))
    d4 = (np.log(S / option_barrier) + (risk_free_rate - 1/2 * volatility**2) * time_to_maturity) / (volatility * np.sqrt(time_to_maturity))
    d5 = (np.log(S / option_barrier) - (risk_free_rate - 1/2 * volatility**2) * time_to_maturity) / (volatility * np.sqrt(time_to_maturity))
    d6 = (np.log(S / option_barrier) - (risk_free_rate + 1/2 * volatility**2) * time_to_maturity) / (volatility * np.sqrt(time_to_maturity))
    d7 = (np.log(S * option_strike / option_barrier**2) - (risk_free_rate - 1/2 * volatility**2) * time_to_maturity) / (volatility * np.sqrt(time_to_maturity))
    d8 = (np.log(S * option_strike / option_barrier**2) - (risk_free_rate + 1/2 * volatility**2) * time_to_maturity) / (volatility * np.sqrt(time_to_maturity))
    

    return(
        S * (scipy.stats.norm.cdf(d1) - scipy.stats.norm.cdf(d3) - b * (scipy.stats.norm.cdf(d6) - scipy.stats.norm.cdf(d8))) -
        option_strike * np.exp(-risk_free_rate * time_to_maturity) * (scipy.stats.norm.cdf(d2) - scipy.stats.norm.cdf(d4) -
        a * (scipy.stats.norm.cdf(d5) - scipy.stats.norm.cdf(d7)))
    )



def terminal_barrier_call_option_price(
    option_barrier: float,
    option_strike: float,
    time_to_maturity: float,
    S: float,
    volatility: float,
    risk_free_rate: float
):
    
    d1 = (np.log(S / option_strike) + (risk_free_rate + 1/2 * volatility**2) * time_to_maturity) / (volatility * np.sqrt(time_to_maturity))
    d2 = (np.log(S / option_strike) + (risk_free_rate - 1/2 * volatility**2) * time_to_maturity) / (volatility * np.sqrt(time_to_maturity))
    d3 = (np.log(S / option_barrier) + (risk_free_rate + 1/2 * volatility**2) * time_to_maturity) / (volatility * np.sqrt(time_to_maturity))
    d4 = (np.log(S / option_barrier) + (risk_free_rate - 1/2 * volatility**2) * time_to_maturity) / (volatility * np.sqrt(time_to_maturity))

    return(
        S * (scipy.stats.norm.cdf(d1) - scipy.stats.norm.cdf(d3)) -
        option_strike * np.exp(-risk_free_rate * time_to_maturity) * (scipy.stats.norm.cdf(d2) - scipy.stats.norm.cdf(d4))
    )



### Funkcje prawdopodobieństw trafienia w barierę (ciągła bariera oraz bariera w momencie zapadnięcia)

def barrier_hit_probability(
    B: float,
    time_to_maturity: float,
    S: float,
    volatility: float,
    risk_free_rate: float  
):
    mu = risk_free_rate - volatility**2 / 2
    a = scipy.stats.norm.cdf((np.log(S/B) + mu * time_to_maturity)/(volatility * np.sqrt(time_to_maturity)))
    b = scipy.stats.norm.cdf((np.log(S/B) - mu * time_to_maturity)/(volatility * np.sqrt(time_to_maturity)))
    return a + b * (B / S)**(2 * mu / volatility**2)



def terminal_barrier_exceed_prob(
    S: float,
    B: float,
    volatility: float,
    risk_free_rate: float,
    time_to_maturity: float
):
    d_barrier = (np.log(S / B) + (risk_free_rate - 0.5 * volatility**2) * time_to_maturity) / (
        volatility * np.sqrt(time_to_maturity)
    )
    return scipy.stats.norm.cdf(d_barrier)



### Funkcje symulacji GBM

def crude_gbm_simulator(
    S0: float,
    volatility: float,
    drift: float,
    t: float,
    n: int,
    M: int
):

    dt = t / n
    brownian_increments = np.random.normal(loc = 0, scale = np.sqrt(dt), size = n*M).reshape(M, n)
    brownian_increments_transformed = (drift - volatility**2 / 2) * np.tile(np.arange(1, n + 1), M).reshape(M, n)*dt + volatility * np.cumsum(brownian_increments, 1)
    brownian_increments_transformed = np.column_stack((np.ones(M).reshape(M, 1), np.exp(brownian_increments_transformed)))
    
    return S0*brownian_increments_transformed



def stratification_gbm_simulator(
    S0: float,
    volatility: float,
    drift: float,
    t: float,
    n: int,
    M: int,
    num_of_strats: int
):

    if M % num_of_strats != 0:
        raise ValueError('Liczba symulacji musi być podzielna przez liczbę strat')

    dt = t / n
    
    normals = np.random.normal(loc = 0, scale = 1, size = n*M).reshape(M, n)
    normalized_normals = normals / (np.sum(normals**2, axis = 1)**(1/2)).reshape(M, 1)

    uniform_variables = np.random.uniform(low = 0, high = 1, size = M)
    stratum_indices = np.repeat(np.arange(num_of_strats), int(M / num_of_strats))
    transformed_uniforms = (stratum_indices + uniform_variables) / num_of_strats

    radii = scipy.stats.chi2.ppf(transformed_uniforms, n)
    radii = np.sqrt(radii.reshape(M, 1))

    stratified_normals = radii * normalized_normals

    A_matrix = np.tril(np.full((n, n), 1 / np.sqrt(n)))

    brownian_motion_trajectories = np.transpose(np.matmul(A_matrix, np.transpose(stratified_normals)))

    return(
        S0 * np.column_stack((np.ones(M).reshape(M, 1), np.exp((drift - volatility**2 / 2) * np.tile(np.arange(1, n + 1), M).reshape(M, n)*dt + volatility * brownian_motion_trajectories)))
    )



def antithetic_gbm_simulator(
    S0: float,
    volatility: float,
    drift: float,
    t: float,
    n: int,
    M: int
):

    if M % 2 != 0:
        raise ValueError("Liczba symulacji musi być parzysta")

    dt = t / n
    brownian_increments = np.zeros(n*M).reshape(M, n)
    brownian_increments[0:int(M/2), :] = np.random.normal(loc = 0, scale = np.sqrt(dt), size = n*int(M/2)).reshape(int(M/2), n)
    brownian_increments[int(M/2):, :] = -brownian_increments[0:int(M/2), :]
    brownian_increments_transformed = (drift - volatility**2 / 2) * np.tile(np.arange(1, n + 1), M).reshape(M, n)*dt + volatility * np.cumsum(brownian_increments, 1)
    brownian_increments_transformed = np.column_stack((np.ones(M).reshape(M, 1), np.exp(brownian_increments_transformed)))
    
    return S0*brownian_increments_transformed



### Funkcje wyznaczania ceny opcji (estymatory)

def call_option_value_standard_estimator(
    S: np.ndarray,
    option_strike: float,
    option_barrier: float,
    volatility: float,
    risk_free_rate: float,
    time_to_maturity: float,
    method: str,
    broadie_glasserman_correction: bool = False,
    brownian_bridge_correction: bool = False
):

    if broadie_glasserman_correction and brownian_bridge_correction:
        raise ValueError("Tylko jeden rodzaj korekty na raz dopuszczalny")

    if brownian_bridge_correction:
        n = S.shape[1] - 1

        S_start = S[:, :-1]  # kolumny 0 do N-1
        S_end = S[:, 1:]     # kolumny 1 do N
        safe_paths = np.all(S < option_barrier, axis = 1)

        p_safe_intervals = 1.0 - np.exp(-2.0 * np.log(option_barrier / S_start) * np.log(option_barrier / S_end) / ((volatility ** 2) * (time_to_maturity/n)))
        P_safe_full = np.prod(p_safe_intervals, axis=1) * safe_paths

        final_values = S[:, -1]
        payoff_values = np.maximum(0, final_values - option_strike) * P_safe_full

        if method == 'AE':
            payoff_values1 = payoff_values[:int(len(final_values)/2)]
            payoff_values2 = payoff_values[int(len(final_values)/2):]
            cor_estimate = np.corrcoef(np.exp(-risk_free_rate*time_to_maturity)*payoff_values1, np.exp(-risk_free_rate*time_to_maturity)*payoff_values2)[0, 1]

            return(
                np.exp(-risk_free_rate*time_to_maturity) * np.mean(payoff_values), cor_estimate
            )

        else:
            return(
                np.exp(-risk_free_rate*time_to_maturity) * np.mean(payoff_values)
            )

    if broadie_glasserman_correction:
        n = S.shape[1] - 1
        c_const = 0.5826
        option_barrier = option_barrier * np.exp(-c_const * volatility * np.sqrt(time_to_maturity/n))

    safe_paths = np.all(S < option_barrier, axis = 1)
    final_values = S[:, -1]
    payoff_values = np.maximum(0, final_values - option_strike) * safe_paths

    if method == 'AE':
        payoff_values1 = payoff_values[:int(len(final_values)/2)]
        payoff_values2 = payoff_values[int(len(final_values)/2):]
        cor_estimate = np.corrcoef(np.exp(-risk_free_rate*time_to_maturity)*payoff_values1, np.exp(-risk_free_rate*time_to_maturity)*payoff_values2)[0, 1]

        return(
            np.exp(-risk_free_rate*time_to_maturity) * np.mean(payoff_values), cor_estimate
        )

    else:
        return(
            np.exp(-risk_free_rate*time_to_maturity) * np.mean(payoff_values)
        )



def call_option_value_control_variate_estimator(
    S0: float,
    volatility: float,
    option_strike: float,
    option_barrier: float,
    risk_free_rate: float,
    time_to_maturity: float,
    n: int,
    M: int,
    simulation_method: str = 'CMC', # 'CMC', 'SE', 'AE'
    num_of_strats: int = 10,
    control_variate_type: str = 'maturity_brownian_value', # 'maturity_brownian_value', 'vanilla_option_value'
    broadie_glasserman_correction: bool = False,
    brownian_bridge_correction: bool = False,

):

    def vanilla_call_option_price(
        option_strike: float,
        time_to_maturity: float,
        S: float,
        volatility: float,
        risk_free_rate: float
    ):   
        
        d1 = (np.log(S / option_strike) + (risk_free_rate + 1/2 * volatility**2) * time_to_maturity) / (volatility * np.sqrt(time_to_maturity))
        d2 = (np.log(S / option_strike) + (risk_free_rate - 1/2 * volatility**2) * time_to_maturity) / (volatility * np.sqrt(time_to_maturity)) 

        return(
            S * scipy.stats.norm.cdf(d1) -
            option_strike * np.exp(-risk_free_rate * time_to_maturity) * scipy.stats.norm.cdf(d2)
        )

    def crude_gbm_simulator(
        S0: float,
        volatility: float,
        drift: float,
        t: float,
        n: int,
        M: int
    ):

        dt = t / n
        brownian_increments = np.random.normal(loc = 0, scale = np.sqrt(dt), size = n*M).reshape(M, n)
        brownian_increments_transformed = (drift - volatility**2 / 2) * np.tile(np.arange(1, n + 1), M).reshape(M, n)*dt + volatility * np.cumsum(brownian_increments, 1)
        brownian_increments_transformed = np.column_stack((np.ones(M).reshape(M, 1), np.exp(brownian_increments_transformed)))
        
        return S0*brownian_increments_transformed, np.cumsum(brownian_increments, axis = 1)

    def stratification_gbm_simulator(
        S0: float,
        volatility: float,
        drift: float,
        t: float,
        n: int,
        M: int,
        num_of_strats: int
    ):

        if M % num_of_strats != 0:
            raise ValueError('Liczba symulacji musi być podzielna przez liczbę strat')

        dt = t / n
        
        normals = np.random.normal(loc = 0, scale = 1, size = n*M).reshape(M, n)
        normalized_normals = normals / (np.sum(normals**2, axis = 1)**(1/2)).reshape(M, 1)

        uniform_variables = np.random.uniform(low = 0, high = 1, size = M)
        stratum_indices = np.repeat(np.arange(num_of_strats), int(M / num_of_strats))
        transformed_uniforms = (stratum_indices + uniform_variables) / num_of_strats

        radii = scipy.stats.chi2.ppf(transformed_uniforms, n)
        radii = np.sqrt(radii.reshape(M, 1))

        stratified_normals = radii * normalized_normals

        A_matrix = np.tril(np.full((n, n), 1 / np.sqrt(n)))

        brownian_motion_trajectories = np.transpose(np.matmul(A_matrix, np.transpose(stratified_normals)))

        return(
            S0 * np.column_stack((np.ones(M).reshape(M, 1), np.exp((drift - volatility**2 / 2) * np.tile(np.arange(1, n + 1), M).reshape(M, n)*dt + volatility * brownian_motion_trajectories))),
            brownian_motion_trajectories
        )

    def antithetic_gbm_simulator(
        S0: float,
        volatility: float,
        drift: float,
        t: float,
        n: int,
        M: int
    ):

        if M % 2 != 0:
            raise ValueError("Liczba symulacji musi być parzysta")

        dt = t / n
        brownian_increments = np.zeros(n*M).reshape(M, n)
        brownian_increments[0:int(M/2), :] = np.random.normal(loc = 0, scale = np.sqrt(dt), size = n*int(M/2)).reshape(int(M/2), n)
        brownian_increments[int(M/2):, :] = -brownian_increments[0:int(M/2), :]
        brownian_increments_transformed = (drift - volatility**2 / 2) * np.tile(np.arange(1, n + 1), M).reshape(M, n)*dt + volatility * np.cumsum(brownian_increments, 1)
        brownian_increments_transformed = np.column_stack((np.ones(M).reshape(M, 1), np.exp(brownian_increments_transformed)))
        
        return S0*brownian_increments_transformed, np.cumsum(brownian_increments, axis = 1)

    if broadie_glasserman_correction and brownian_bridge_correction:
        raise ValueError("Tylko jeden rodzaj korekty na raz dopuszczalny")

    if simulation_method not in ['CMC', 'SE', 'AE']: # or n != 1
        raise ValueError("Niepoprawna metoda generowania GBM (dopuszczalne: CMC, SE, AE)")

    if simulation_method == 'CMC':

        S, brownian_motion_trajectories = crude_gbm_simulator(
            S0 = S0,
            volatility = volatility,
            drift = risk_free_rate,
            t = time_to_maturity,
            n = n,
            M = M
        )

    if simulation_method == 'SE':

        S, brownian_motion_trajectories = stratification_gbm_simulator(
            S0 = S0,
            volatility = volatility,
            drift = risk_free_rate,
            t = time_to_maturity,
            n = n,
            M = M,
            num_of_strats = num_of_strats
        )

    if simulation_method == 'AE':

        S, brownian_motion_trajectories = antithetic_gbm_simulator(
            S0 = S0,
            volatility = volatility,
            drift = risk_free_rate,
            t = time_to_maturity,
            n = n,
            M = M
        )

    final_values = S[:, -1]
    final_brownian_motion_values = brownian_motion_trajectories[:, -1]

    if brownian_bridge_correction:
        n = S.shape[1] - 1
        S_start = S[:, :-1]  
        S_end = S[:, 1:] 
        safe_paths = np.all(S < option_barrier, axis = 1)

        p_safe_intervals = 1.0 - np.exp(-2.0 * np.log(option_barrier/ S_start) * np.log(option_barrier / S_end) / ((volatility ** 2) * (time_to_maturity/n)))
        P_safe_full = np.prod(p_safe_intervals, axis=1) * safe_paths

        discounted_payoff_values = np.exp(-risk_free_rate*time_to_maturity) * np.maximum(0, final_values - option_strike) * P_safe_full


    if broadie_glasserman_correction:
        c_const = 0.5826
        option_barrier = option_barrier * np.exp(-c_const * volatility * np.sqrt(time_to_maturity/n))
        safe_paths = np.all(S < option_barrier, axis = 1)
        discounted_payoff_values = np.exp(-risk_free_rate*time_to_maturity) * np.maximum(0, final_values - option_strike) * safe_paths

    if not brownian_bridge_correction and not broadie_glasserman_correction:
        safe_paths = np.all(S < option_barrier, axis = 1)
        discounted_payoff_values = np.exp(-risk_free_rate*time_to_maturity) * np.maximum(0, final_values - option_strike) * safe_paths

    if control_variate_type == 'maturity_brownian_value':
        cov_estimate = covariance(discounted_payoff_values, final_brownian_motion_values)
        cor_estimate = np.corrcoef(discounted_payoff_values, final_brownian_motion_values)[0, 1]
        var_estimate = np.var(final_brownian_motion_values)
        coefficient = cov_estimate/var_estimate      
        control_variates = final_brownian_motion_values

    elif control_variate_type == 'vanilla_option_value':
        vov = vanilla_call_option_price(
            option_strike = option_strike,
            time_to_maturity = time_to_maturity,
            S = S0,
            volatility = volatility,
            risk_free_rate = risk_free_rate    
        )
        vanilla_option_discounted_payoff_values = np.exp(-risk_free_rate*time_to_maturity) * np.maximum(0, final_values - option_strike)
        cov_estimate = covariance(discounted_payoff_values, vanilla_option_discounted_payoff_values)
        cor_estimate = np.corrcoef(discounted_payoff_values, vanilla_option_discounted_payoff_values)[0, 1]
        var_estimate = np.var(vanilla_option_discounted_payoff_values)
        coefficient = cov_estimate/var_estimate
        control_variates = vanilla_option_discounted_payoff_values - vov

    elif control_variate_type == 'maturity_asset_value':
        discounted_final_asset_values = final_values * np.exp(-risk_free_rate*time_to_maturity)
        cov_estimate = covariance(discounted_payoff_values, discounted_final_asset_values)
        cor_estimate = np.corrcoef(discounted_payoff_values, discounted_final_asset_values)[0, 1]
        var_estimate = np.var(discounted_final_asset_values)
        coefficient = cov_estimate/var_estimate
        control_variates = discounted_final_asset_values - S0

    diffed_values = discounted_payoff_values - coefficient*control_variates

    return(
        np.mean(diffed_values), cor_estimate
    )



### Metoda LSMC

def longstaff_schwartz_monte_carlo(
    S0: np.ndarray,  
    option_strike: float,
    option_barrier: float,
    risk_free_rate: float,
    volatility: float, 
    time_to_maturity: float,
    n: int,
    M: int,
    method: str,
    simulation_method: str,
    num_of_strats: int
):

    def crude_gbm_simulator(
        S0: float,
        volatility: float,
        drift: float,
        t: float,
        n: int,
        M: int
    ):

        dt = t / n
        brownian_increments = np.random.normal(loc = 0, scale = np.sqrt(dt), size = n*M).reshape(M, n)
        brownian_increments_transformed = (drift - volatility**2 / 2) * np.tile(np.arange(1, n + 1), M).reshape(M, n)*dt + volatility * np.cumsum(brownian_increments, 1)
        brownian_increments_transformed = np.column_stack((np.ones(M).reshape(M, 1), np.exp(brownian_increments_transformed)))
        
        return S0*brownian_increments_transformed, np.cumsum(brownian_increments, axis = 1)

    def stratification_gbm_simulator(
        S0: float,
        volatility: float,
        drift: float,
        t: float,
        n: int,
        M: int,
        num_of_strats: int
    ):

        if M % num_of_strats != 0:
            raise ValueError('Liczba symulacji musi być podzielna przez liczbę strat')

        dt = t / n
        
        normals = np.random.normal(loc = 0, scale = 1, size = n*M).reshape(M, n)
        normalized_normals = normals / (np.sum(normals**2, axis = 1)**(1/2)).reshape(M, 1)

        uniform_variables = np.random.uniform(low = 0, high = 1, size = M)
        stratum_indices = np.repeat(np.arange(num_of_strats), int(M / num_of_strats))
        transformed_uniforms = (stratum_indices + uniform_variables) / num_of_strats

        radii = scipy.stats.chi2.ppf(transformed_uniforms, n)
        radii = np.sqrt(radii.reshape(M, 1))

        stratified_normals = radii * normalized_normals

        A_matrix = np.tril(np.full((n, n), 1 / np.sqrt(n)))

        brownian_motion_trajectories = np.transpose(np.matmul(A_matrix, np.transpose(stratified_normals)))

        return(
            S0 * np.column_stack((np.ones(M).reshape(M, 1), np.exp((drift - volatility**2 / 2) * np.tile(np.arange(1, n + 1), M).reshape(M, n)*dt + volatility * brownian_motion_trajectories))),
            brownian_motion_trajectories
        )

    def antithetic_gbm_simulator(
        S0: float,
        volatility: float,
        drift: float,
        t: float,
        n: int,
        M: int
    ):

        if M % 2 != 0:
            raise ValueError("Liczba symulacji musi być parzysta")

        dt = t / n
        brownian_increments = np.zeros(n*M).reshape(M, n)
        brownian_increments[0:int(M/2), :] = np.random.normal(loc = 0, scale = np.sqrt(dt), size = n*int(M/2)).reshape(int(M/2), n)
        brownian_increments[int(M/2):, :] = -brownian_increments[0:int(M/2), :]
        brownian_increments_transformed = (drift - volatility**2 / 2) * np.tile(np.arange(1, n + 1), M).reshape(M, n)*dt + volatility * np.cumsum(brownian_increments, 1)
        brownian_increments_transformed = np.column_stack((np.ones(M).reshape(M, 1), np.exp(brownian_increments_transformed)))
        
        return S0*brownian_increments_transformed, np.cumsum(brownian_increments, axis = 1)



    if method == 'CMC' or simulation_method == 'CMC':

        S, brownian_motion_trajectories = crude_gbm_simulator(
            S0 = S0,
            volatility = volatility,
            drift = risk_free_rate,
            t = time_to_maturity,
            n = n,
            M = M
        )

    if method == 'SE' or simulation_method == 'SE':

        S, brownian_motion_trajectories = stratification_gbm_simulator(
            S0 = S0,
            volatility = volatility,
            drift = risk_free_rate,
            t = time_to_maturity,
            n = n,
            M = M,
            num_of_strats = num_of_strats
        )

    if method == 'AE' or simulation_method == 'AE':

        S, brownian_motion_trajectories = antithetic_gbm_simulator(
            S0 = S0,
            volatility = volatility,
            drift = risk_free_rate,
            t = time_to_maturity,
            n = n,
            M = M
        )

    n_steps = S.shape[1] - 1
    
    time_step = time_to_maturity / n_steps
    discount_rate = np.exp(-risk_free_rate * time_step)   
    
    safe_paths = np.ones_like(S, dtype=bool)
    for t in range(1, n_steps + 1):
        safe_paths[:, t] = safe_paths[:, t-1] & (S[:, t] < option_barrier)

    option_values = np.maximum(S[:, -1] - option_strike, 0.0)
    option_values[~safe_paths[:, -1]] = 0.0
    
    for t in range(n_steps - 1, 0, -1):
        option_values = discount_rate * option_values
        
        safe_t = safe_paths[:, t]
        option_values[~safe_t] = 0.0
        
        in_the_money_paths = (S[:, t] > option_strike) & safe_t
        
        if np.sum(in_the_money_paths) == 0:
            continue
        
        current_price_values = S[in_the_money_paths, t]
        continuation_cashflows = option_values[in_the_money_paths]
        
        X_reg = np.vstack([
            np.ones_like(current_price_values),
            current_price_values,
            current_price_values**2,
            current_price_values**3
        ]).T
        coeffs = np.linalg.lstsq(X_reg, continuation_cashflows, rcond=None)[0]
        
        continuation_estimate = X_reg @ coeffs
        exercise_values = current_price_values - option_strike
        
        option_values[in_the_money_paths] = np.where(
            exercise_values > continuation_estimate,
            exercise_values,
            continuation_cashflows
        )

    option_values = discount_rate * option_values

    if method in ['CMC', 'AE', 'SE']:     
        return np.mean(option_values)

    else:
        final_brownian_motion_values = brownian_motion_trajectories[:, -1]
        cov_estimate = covariance(option_values, final_brownian_motion_values)
        #cor_estimate = np.corrcoef(discounted_payoff_values, final_brownian_motion_values)[0, 1]
        var_estimate = np.var(final_brownian_motion_values)
        coefficient = cov_estimate/var_estimate      
        control_variates = final_brownian_motion_values
        diffed_values = option_values - coefficient*control_variates

        return np.mean(diffed_values)
    