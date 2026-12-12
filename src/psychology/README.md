# Experimental Human & Captain Decision Modeling (`src/psychology/`)

> **Experimental Status:** `src/psychology/` is an experimental behavioral layer decoupled from the core physical fluid-mechanics engine. It defaults to `off` across production validation pipelines and can be toggled to `on` or `compare` (two-pass Common Random Numbers counterfactual mode) via CLI, Python runners, or YAML dossiers.

## Module Architecture

1. **`doctrine.py` (`Year` $\times$ `Flag` $\times$ `Service` Priors & Hostile-Port Masks):**
   - Resolves institutional seamanship incentives (`DoctrinePriors`) jointly from `year`, `flag` (`spanish`, `british`, `french`, `dutch`, `us`, `pirate_privateer`, `merchant_flag_of_convenience`), and `service_type` (`treasure_convoy`, `naval_warship`, `merchant_freighter`, `passenger_liner`, `privateer_smuggler`, `training_ship`).
   - Encodes chronometer adoption lags between naval warships and merchantmen, the ~1910 wireless SOS threshold for offshore rescue expectation, crew-complement pumping manpower scaling, and wartime hostile-port avoidance (`is_roadstead_friendly`).
2. **`persona.py` (`CaptainPersonaProfile` — Klein RPD + Prospect Theory):**
   - Layers bounded Hierarchical Bayesian cognitive-trait adjustments ($\boldsymbol{\theta} = \boldsymbol{\theta}_{\text{era,flag}} + \Delta\boldsymbol{\theta}_{\text{captain}}$) over the doctrine baseline: loss-frame risk seeking ($\gamma_{\text{risk}}$), local shoal familiarity ($\kappa_{\text{local}}$), plan-continuation bias ($\beta_{\text{plan}}$), crisis composure ($\sigma_{\text{composure}}$), tactical beaching affinity, and asymmetric objective weights ($w_{\text{crew}}, w_{\text{cargo}}, w_{\text{evasion}}, w_{\text{duty}}$).
   - Reverts cleanly to $\Delta\boldsymbol{\theta} = \mathbf{0}$ (`NEUTRAL_CAPTAIN_PERSONA`) whenever a ship's commander is unknown.
3. **`fatigue.py` (Crew Stamina & Manual Bilge-Pump Degradation):**
   - Evolves continuous crew stamina $E_{\text{crew}}(t) \in [0.08, 1.0]$ under storm wave height, active flooding, and night watches, modulating manual bilge-pump flooding rates and quantal-response decision noise $\tau(t)$.
4. **`belief.py` ("Phantom Position" Navigator Dead-Reckoning Belief):**
   - Accumulates unmeasured ocean-current set during overcast storm skies proportional to $1 - \kappa_{\text{nav}}(\text{year}, \text{flag}, \kappa_{\text{local}})$ until lead-line shoaling ($\le 28\text{ m}$) triggers an acute coastal surprise fix.
5. **`policy.py` (`CaptainPsychologyEngine` & Isolated CRN Stream):**
   - Evaluates discrete crisis actions (`FIGHT_FOR_SEA_ROOM`, `PLAN_CONTINUATION`, `RUN_FOR_SHELTER`, `INTENTIONAL_BEACHING`, `HEAVE_TO_CONSERVATIVE`, `CLUB_HAUL_ANCHOR_STAND`, `JETTISON_AND_SURVIVE`, `LAUNCH_BOATS_ABANDON`) using an isolated `psych_rng` stream so `compare` mode preserves Common Random Numbers across pure-physics and behavioral passes.
