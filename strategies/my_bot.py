# Name: Avishkar Dwivedi
# College: Birla Institute of Technology , Mesra, Ranchi
# Roll Number: IMH/10015/22

import random
import math

# Calibrated tick values per power AND PER ROUND (measured on current spec).
POWER_VALUES = {
    "FORESIGHT":    {1: 0.76, 2: 1.16, 3: 1.48, 4: 1.97, 5: 2.02},
    "TRICK_ROOM":   {1: 1.14, 2: 0.00, 3: 0.00, 4: 0.60, 5: 0.52},
    "SUBSTITUTE":   {1: 1.46, 2: 1.15, 3: 0.95, 4: 0.57, 5: 0.29},
    "STEALTH_ROCK": {1: 1.51, 2: 0.75, 3: 0.75, 4: 0.75, 5: 0.00},
    "TRANSFORM":    {1: 1.58, 2: 1.24, 3: 1.31, 4: 0.00, 5: 0.00},
}

# Base fraction of fair value to bid in a first-price auction.
BASE_SHADE = 0.60

FLAT_THRESHOLD = 1
OPP_FLAT_THRESHOLD = 2.0
DENIAL_WEIGHT = 0.0

class Bot:
    name = "BayesianVolBidder"

    def reset(self, seat, config, seed):
        self.seat = seat
        self.config = config
        self.rng = random.Random(seed)
        self._anchor = {}
        self._opp_anchor = {}

    def _get_anchor(self, obs, quote):
        r = obs.round
        if r not in self._anchor:
            if not obs.is_maker and quote is not None:
                self._anchor[r] = (quote[0] + quote[1]) / 2
                self._opp_anchor[r] = self._anchor[r]
            else:
                self._anchor[r] = 0.0
        return self._anchor[r]

    def _get_bayesian_expected_k(self, signal_m, known_leak=None):
        """
        Uses a Bayesian Shrinkage Estimator. Maps the opponent's noisy quote 
        signal against the strict Binomial distribution of the remaining coins.
        """
        if signal_m is None:
            return 0.0
        
        known_sum = sum(known_leak) if known_leak else 0
        known_count = len(known_leak) if known_leak else 0
        unknown_count = 20 - known_count
        
        # If we have total foresight, there is no probability left to calculate.
        if unknown_count == 0:
            return float(known_sum)
            
        # The opponent's quote covers their whole hand. 
        # The signal for the part we DON'T know is the total signal minus what we DO know.
        target_signal = signal_m - known_sum
        
        numerator = 0.0
        denominator = 0.0
        sigma = 3.0 # Assumed standard deviation of their quoting noise (distortion)
        
        # Iterate through all possible sums of the unknown coins
        for k_unknown in range(-unknown_count, unknown_count + 1, 2):
            p_heads = (k_unknown + unknown_count) // 2
            
            # Prior: Combinatoric probability of this exact coin sum
            prior = math.comb(unknown_count, p_heads) 
            
            # Likelihood: How likely they are to quote their signal given this true sum (Gaussian)
            likelihood = math.exp(-((target_signal - k_unknown) ** 2) / (2 * sigma ** 2))
            
            unnorm_posterior = prior * likelihood
            numerator += k_unknown * unnorm_posterior
            denominator += unnorm_posterior
            
        expected_unknown = numerator / denominator if denominator > 0 else 0.0
        return float(known_sum + expected_unknown)

    def _opponent_k(self, obs):
        earlier = [k for k in self._opp_anchor if k < obs.round]
        if not earlier:
            return None
        raw_anchor = self._opp_anchor[max(earlier)]
        # Use Bayesian estimation for our read of them
        return self._get_bayesian_expected_k(raw_anchor, obs.foresight)

    def _value(self, obs, quote=None):
        if obs.is_maker or quote is None:
            return float(obs.k_mine + sum(obs.foresight))
            
        raw_anchor = self._get_anchor(obs, quote)
        
        # Bayesian upgrade: calculate true E[K_opp]
        expected_opp_k = self._get_bayesian_expected_k(raw_anchor, obs.foresight)
        return float(expected_opp_k + obs.k_mine)

    def _power_value(self, obs, name):
        return POWER_VALUES.get(name, {}).get(obs.round, 0.5)

    def _transform_value(self, obs):
        swap = self._power_value(obs, "TRANSFORM")
        if abs(obs.k_mine) <= FLAT_THRESHOLD:
            return swap

        opp_k = self._opponent_k(obs)
        if opp_k is not None and abs(opp_k) <= OPP_FLAT_THRESHOLD:
            return swap * DENIAL_WEIGHT
        return 0.0

    def bid(self, obs, offered):
        if not offered or obs.te_mine <= 0:
            return {}

        out = {}
        
        # Dynamic Volatility Scaling 
        certainty_factor = obs.round / 5.0 
        dynamic_shade = BASE_SHADE + (0.10 * certainty_factor)

        for name in offered:
            if name == "TRANSFORM":
                v = self._transform_value(obs)
            else:
                v = self._power_value(obs, name)

            if v <= 0:
                continue

            fair_te = v / self.config.TE_SALVAGE
            bid_amount = max(0, min(int(fair_te * dynamic_shade), obs.te_mine))
            out[name] = bid_amount

        return out

    def quote(self, obs):
        v = round(obs.k_mine + sum(obs.foresight))
        cap = obs.final_cap
        lo = v - cap // 2
        return (lo, lo + cap)

    def respond(self, obs, quote, turn):
        bid_price, ask_price = quote
        v = self._value(obs, quote)

        edge_buy = v - ask_price
        edge_sell = bid_price - v

        thresh = 0.0
        if "SUBSTITUTE" in obs.powers_mine:
            thresh -= 1.0

        if edge_buy > thresh and edge_buy >= edge_sell:
            return "ACCEPT_BUY"
        if edge_sell > thresh:
            return "ACCEPT_SELL"

        w = max(0, (ask_price - bid_price) - self.config.MIN_REDUCTION)
        center = max(bid_price, min(round(v), ask_price - w))
        return ("COUNTER", center, center + w)

    def use_transform(self, obs):
        return abs(obs.k_mine) <= FLAT_THRESHOLD