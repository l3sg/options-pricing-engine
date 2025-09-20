import math
import numpy as np
import matplotlib.pyplot as plt

def normal_cdf(x):
    """Approximation of cumulative normal distribution"""

    if x < -8:
        return 0 # very negative values = almost 0% chance
    elif x > 8:
        return 1 # very positive values = almost 100% chance

    else:
    # These are magic math constants (don't worry about them)
        a1 = 0.254829592
        a2 = -0.284496736
        a3 = 1.421413741
        a4 = -1.453152027
        a5 = 1.061405429
        p = 0.3275911

        # Get sign and make x positive
        sign = 1 if x >= 0 else -1
        x = abs(x)

        # Magic formula 
        t = 1.0 / (1.0 + p * x)
        y = 1.0 - (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t * math.exp(-x * x)

        return 0.5 * (1.0 + sign * y)


def black_scholes(S, K, T, r, sigma, option_type='call'):
    """Calculate option price using Black-Scholes formula"""


    # Handle edge cases ie: time is 0 or negative
    if T <= 0:
        if option_type == 'call':
            return max(0, S - K) #only intrinsec value left
        else: 
            return max(0, K - S) #only intrinsec value left

    #calculate d1 and d2(prob inputs)
    d1 = (math.log(S / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)

    
    #calc option price usiing prob
    if option_type == 'call':
        # call formula: S * N(d1) - K * e^(-rT) * N(d2)
        return S * normal_cdf(d1) - K * math.exp(-r * T) * normal_cdf(d2)

    else:
        #put formula: K * e^(-rT) * N(-d2) - S * N(-d1)
        return K * math.exp(-r * T) * normal_cdf(-d2) - S * normal_cdf(-d1)
    
    

def calculate_greeks(S, K, T, r, sigma, option_type='call'):
    """Calculate option Greeks using numerical derivatives"""

    #small changes for calc derivatives
    stock_epsilon = 0.01 #stock price change by 1 cent
    time_epsilon = 1/365 #time change by 1 day
    vol_epsilon = 0.01 #change in volatility by 1%

    #get base price
    base_price = black_scholes(S, K, T, r, sigma, option_type)

    #calc delta
    price_up= black_scholes(S + stock_epsilon, K, T, r, sigma, option_type)
    price_down = black_scholes(S - stock_epsilon, K, T, r, sigma, option_type)
    delta = (price_up - price_down) / (2 * stock_epsilon)

    #calc theta
    if T > time_epsilon:
        price_tomorrow = black_scholes(S, K, T - time_epsilon, r, sigma, option_type)
        theta = price_tomorrow - base_price #will be negative for time decay

    else:
        theta = 0

    #calc vega
    price_high_vol = black_scholes(S, K, T, r, sigma + vol_epsilon, option_type)
    price_low_vol = black_scholes(S, K, T, r, sigma - vol_epsilon, option_type)
    vega = (price_high_vol - price_low_vol) / (2 * vol_epsilon)

    return {'delta': delta, 'theta': theta, 'vega': vega}



# Also try the Jarrow-Rudd method (equal probabilities)
def binomial_tree_jr(S, K, T, r, sigma, n_steps, option_type='call'):
    """Jarrow-Rudd binomial tree (equal probabilities)"""

    dt = T / n_steps
    u = math.exp((r - 0.5 * sigma**2) * dt + sigma * math.sqrt(dt))
    d = math.exp((r - 0.5 * sigma**2) * dt - sigma * math.sqrt(dt))
    p = 0.5  # Equal probabilities

    # Rest is the same as before
    option_values = []
    for i in range(n_steps + 1):
        ST = S * (u ** (n_steps - i)) * (d ** i)
        if option_type == 'call':
            payoff = max(0, ST - K)
        else:
            payoff = max(0, K - ST)
        option_values.append(payoff)

    for level in range(n_steps - 1, -1, -1):
        new_option_values = []
        for i in range(level + 1):
            expected = p * option_values[i] + (1 - p) * option_values[i + 1]
            discounted = expected * math.exp(-r * dt)
            new_option_values.append(discounted)
        option_values = new_option_values

    return option_values[0]



def options_calculator_interface():
    """Professional options calculator interface"""

    print("=" * 60)
    print("          PROFESSIONAL OPTIONS PRICING ENGINE")
    print("=" * 60)
    print()

    while True:
        print("OPTIONS:")
        print("1. Calculate option price and Greeks")
        print("2. Compare call vs put")
        print("3. Greeks sensitivity analysis")
        print("4. Exit")
        print()

        choice = input("Select option (1-4): ").strip()

        if choice == '1':
            single_option_calculator()
        elif choice == '2':
            call_put_comparison()
        elif choice == '3':
            greeks_analysis()
        elif choice == '4':
            print("Thank you for using the Options Pricing Engine!")
            break
        else:
            print("Invalid choice. Please try again.\n")

def get_option_inputs():
    """Get option parameters from user"""
    try:
        print("\nEnter option parameters:")
        S = float(input("Current stock price ($): "))
        K = float(input("Strike price ($): "))
        T = float(input("Time to expiration (years): "))
        r = float(input("Risk-free rate (decimal, e.g., 0.05 for 5%): "))
        sigma = float(input("Volatility (decimal, e.g., 0.20 for 20%): "))

        option_type = input("Option type (call/put): ").lower().strip()
        if option_type not in ['call', 'put']:
            option_type = 'call'

        return S, K, T, r, sigma, option_type
    except ValueError:
        print("Invalid input. Using default values.")
        return 100, 105, 0.25, 0.05, 0.20, 'call'



def single_option_calculator():
    """Calculate single option price and Greeks"""
    print("\n" + "="*50)
    print("        SINGLE OPTION CALCULATOR")
    print("="*50)

    S, K, T, r, sigma, option_type = get_option_inputs()

    if S <= 0 or K <= 0 or T <= 0 or sigma <= 0:
        print("Warning: All parameters must be positive! Using absolute values.")
        S, K, T, sigma = abs(S), abs(K), abs(T), abs(sigma)

    # Calculate price and Greeks
    price = black_scholes(S, K, T, r, sigma, option_type)
    greeks = calculate_greeks(S, K, T, r, sigma, option_type)

    d2 = (math.log(S / K) + (r - 0.5 * sigma * sigma) * T) / (sigma * math.sqrt(T))
    prob_itm = normal_cdf(d2) if option_type == 'call' else normal_cdf(-d2)

    # Display results
    print(f"\n{'='*30} RESULTS {'='*30}")
    print(f"Option Type: {option_type.upper()}")
    print(f"Parameters: S=${S}, K=${K}, T={T} years")
    print(f"Risk-free rate: {r*100:.1f}%, Volatility: {sigma*100:.1f}%")
    print()
    print(f"OPTION PRICE: ${price:.4f}")
    print(f"Probability of finishing in-the-money: {prob_itm*100:.1f}%")
    print()
    print("GREEKS:")
    print(f"  Delta:    {greeks['delta']:8.4f}  (If stock moves up $1, option gains ${greeks['delta']:.2f})")
    print(f"  Theta:   {greeks['theta']:8.4f}  (Loses ${abs(greeks['theta']):.2f} per day from time decay)")
    print(f"  Vega:    {greeks['vega']:8.4f}  (If volatility increases 1%, option gains ${greeks['vega']:.2f})")
    print()

    # Interpretation
    if option_type == 'call':
        moneyness = "in-the-money" if S > K else "out-of-the-money" if S < K else "at-the-money"
    else:
        moneyness = "in-the-money" if S < K else "out-of-the-money" if S > K else "at-the-money"

    print(f"STATUS: This {option_type} option is {moneyness}")
    print(f"Break-even: ${K + price if option_type == 'call' else K - price:.2f}")
    print()

def call_put_comparison():
    """Compare call and put options with same parameters"""
    print("\n" + "="*50)
    print("        CALL vs PUT COMPARISON")
    print("="*50)

    S, K, T, r, sigma, _ = get_option_inputs()

    # Calculate both
    call_price = black_scholes(S, K, T, r, sigma, 'call')
    put_price = black_scholes(S, K, T, r, sigma, 'put')
    call_greeks = calculate_greeks(S, K, T, r, sigma, 'call')
    put_greeks = calculate_greeks(S, K, T, r, sigma, 'put')

    print(f"\n{'='*60}")
    print(f"{'Metric':<15} {'CALL':<15} {'PUT':<15} {'Difference':<15}")
    print(f"{'='*60}")
    print(f"{'Price':<15} ${call_price:<14.4f} ${put_price:<14.4f} ${abs(call_price-put_price):<14.4f}")
    print(f"{'Delta':<15} {call_greeks['delta']:<15.4f} {put_greeks['delta']:<15.4f} {abs(call_greeks['delta']-put_greeks['delta']):<15.4f}")
    print(f"{'Theta':<15} {call_greeks['theta']:<15.4f} {put_greeks['theta']:<15.4f} {abs(call_greeks['theta']-put_greeks['theta']):<15.4f}")
    print(f"{'Vega':<15} {call_greeks['vega']:<15.4f} {put_greeks['vega']:<15.4f} {abs(call_greeks['vega']-put_greeks['vega']):<15.4f}")
    print()

def greeks_analysis():
    """Analyze how Greeks change with different stock prices"""
    print("\n" + "="*50)
    print("        GREEKS SENSITIVITY ANALYSIS")
    print("="*50)

    S, K, T, r, sigma, option_type = get_option_inputs()

    print(f"\n{option_type.upper()} Option Greeks vs Stock Price:")
    print(f"{'Stock Price':<12} {'Delta':<8} {'Theta':<8} {'Vega':<8} {'Price':<8}")
    print("-" * 50)

    for stock_price in range(int(S*0.8), int(S*1.2), int(S*0.05)):
        greeks = calculate_greeks(stock_price, K, T, r, sigma, option_type)
        price = black_scholes(stock_price, K, T, r, sigma, option_type)
        print(f"${stock_price:<11} {greeks['delta']:<8.3f} {greeks['theta']:<8.4f} {greeks['vega']:<8.2f} ${price:<7.4f}")
    print()

# Add this to run the interface
if __name__ == "__main__":
    options_calculator_interface()