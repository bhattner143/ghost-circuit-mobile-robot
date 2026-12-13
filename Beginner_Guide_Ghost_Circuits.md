# A Beginner's Guide to *"Fokker–Planck Synthesis of Ghost Circuits"*

**Paper covered:** *Fokker–Planck Synthesis of Ghost Circuits* by Thrishantha Nanayakkara (Dyson School of Design Engineering, Imperial College London) — `ghost_circuit_mobile_robot.pdf`

> **The 30-Second Elevator Pitch:** Imagine swimming upstream in a fast, swirling river behind a boulder. If your body is too stiff or poorly tuned, your muscles have to fight every swirl of water just to stay in place. Real rainbow trout do the opposite: their bodies have just the right springiness to *ride* the swirling whirlpools while barely flexing their muscles. This paper builds a mathematical recipe to **tune a robot's physical body** (its joint springs and shock absorbers)—*without* making its computer brain any smarter—so that when the robot meets a noisy, swirling environment, the body and the water temporarily team up like an invisible, energy-saving circuit: a **"Ghost Circuit."**

---

## 1. Nature's Trick: Why Start With a Fish Behind a Rock?

When river water flows past a rock or cylinder, it doesn't flow smoothly behind it. Instead, alternating whirlpools (called **vortices**, or a *Kármán vortex street*) peel off the left and right sides of the rock and drift downstream.

Biologists discovered two remarkable things studying rainbow trout in these swirling wakes:
1. **Live trout relax their muscles:** Instead of fighting the turbulence, they slalom smoothly between the spinning vortices using dramatically less muscle effort (the *Kármán gait*).
2. **Even a completely limp, passive fish can move upstream:** Because its flexible body naturally bends with the passing vortices, the water's own swirls can push it forward!

![Paper Figure 2: Top-down setup of the 4-link articulated fish behind a cylinder](figures/paper_fig2_fish_setup.png)

This raises a big engineering question for robotics:
**Can we systematically design or tune a robot's physical body ("morphology") so it automatically exploits messy, unpredictable fluid flows?**

---

## 2. What Exactly Is a "Ghost Circuit"?

Usually, when we hear the word **circuit**, we picture copper wires soldered permanently onto a green circuit board, or neurons wired permanently inside a brain.

A **Ghost Circuit (GC)** is different in three ways:
1. **It is temporary (transient):** It doesn't exist when the robot sits on a table, and it disappears when the water stops flowing. It *only* forms when two separate dynamical systems—here, the **flexible fish body** and the **swirling river wake**—interact.
2. **It lives in physical properties, not extra computer code:** Nothing wires the fish to the river. Instead, the fish's physical parameters—its joint **stiffnesses** (`k`, like door springs) and **damping** (`c`, like shock absorbers)—are "poised" (pre-tuned) so that meeting the wake naturally produces helpful motion.
3. **An outside observer judges whether the behavior is "meaningful":** Simply flapping around efficiently isn't enough. An observer defines what counts as useful behavior—for this fish, **holding its target spot in the stream without drifting away, without over-bending its spine, and while using minimal motor battery power**.

![Concept illustration: Before vs. After Ghost Circuit Adaptation](figures/beginner_fig1_ghost_circuit_concept.png)

---

## 3. Two Clocks Ticking: Fast Swimming vs. Slow Body Tuning

One of the most important rules in the paper is **separating time into two completely different speeds**:

1. **The Fast Clock ($t$, inside a single 4-second swim):**
   * The fish's body springs ($k_i$) and dampers ($c_i$) are held **100% fixed**.
   * Its motor controller ("brain") is also held **100% fixed**.
   * The fish interacts rapidly with the swirling water, generating swimming paths and accumulating a behavioral score (position drift + positive motor work + over-bending penalty).
2. **The Slow Clock ($m = 1, 2, \dots, 16$, between trials):**
   * After observing how the fish performed across uncertain water flows, an outer learning loop nudges the physical springs $k_i$ and dampers $c_i$ slightly to reduce the expected penalty before the *next* swim.

**Why hold the body fixed during each 4-second swim?** If a robot rapidly stiffens and softens its springs *while* bending mid-swim, changing the spring stiffness itself injects or removes mechanical energy ("parameter work") and can destabilize the system. Keeping the springs and dampers **frozen** during each swim guarantees honest energy accounting: any savings come purely from having a better-tuned body!

---

## 4. Demystifying the Scary Math Name: "Fokker–Planck"

Why is the paper titled **Fokker–Planck Synthesis**? Let's strip away the jargon.

### The Problem With Tracking Just One Swim
If you toss a ball in a vacuum, physics predicts **one exact trajectory**.
In a turbulent river, the timing of whirlpools jitters randomly. If you run the exact same robot fish twice, one trial might get lucky and ride a vortex smoothly, while the next gets knocked sideways! Judging a body design from **one single trajectory** is like judging an umbrella by checking a single raindrop.

### The Solution: Track a "Probability Cloud" Instead of a Single Dot
Instead of following one fish trajectory $z(t)$, the **Fokker–Planck–Kolmogorov (FPK) equation** tracks an entire **cloud of probability** $p(z, t)$—showing where the fish is *most likely* to be across all possible random water fluctuations.

Every tiny moment, two forces shape this cloud (Equations 1–9 in the paper):
* **Drift ($F$) — Steering the Cloud:** The predictable push of physics (springs, motors, average water drag) moves the cloud's center.
* **Diffusion ($D$) — Spreading the Cloud:** Randomness in the swirling wake spreads the cloud wider over time, just like a drop of blue ink spreading out as it drifts down a creek.

![Intuitive guide to Forward Fokker-Planck clouds and Backward cost sensitivity](figures/beginner_fig2_fpk_intuition.png)

### How Does the Body Know Which Way to Tune? (Forward Meets Backward)
To improve the springs and dampers, the math combines two passes (Sections II-E & II-F):
1. **Forward Equation (FPK, Eq. 8):** Pushes the probability cloud $p(z,t)$ *forward* from start ($t=0$) to finish ($t=T$). It answers: *"Where does this body tend to end up in the water?"*
2. **Backward Equation (Adjoint Cost-to-Go $h(z,t)$, Eq. 20):** Sweeps *backward* from the end of the trial ($t=T$) to the beginning. For every possible state, it calculates: *"If the fish is in this position/velocity right now, how much total penalty is it expected to rack up before the trial ends?"*
3. **The Physical Gradient (Eq. 23):** Multiply where the fish actually spends time ($p$) by how sensitive future penalties ($h$) are to a tiny tweak in spring stiffness $k_i$ or damping $c_i$. That produces an exact "nudge signal" telling each joint whether to get **stiffer** or **softer**!

**How is this computed on a real laptop?** A 4-link fish in water has over a dozen state variables (positions, angles, speeds, wake phase). Solving a smooth 3D grid in 15 dimensions would crash a supercomputer! So in Section VII-C, the author uses a **Particle Ensemble**: simulate **12 "clone" fish** in parallel under the *exact same random river seeds* ("common random numbers"), nudge a spring slightly up and down, and compare the average score.

---

## 5. The Three Experiments: Building Up Step by Step

Rather than jumping straight into a complicated swimming robot, the paper proves the idea in **three stepping stones**, from exact pen-and-paper math to a free-swimming 4-link fish.

### Experiment 1: Connecting Two Separate Toy Systems (Section III)
* **The Setup:** Imagine two completely separate, stable oscillators (like two independent shock-mounted boxes) shaking under correlated random noise. Each has its own fixed local controller, and initially there is **zero connection** between Box 1 and Box 2.
* **The Question:** Can the FPK learning loop invent cross-connections ($a_{12}, a_{21}, b_{12}, b_{21}$) between the two boxes so they help quiet each other down, *without* ever letting the combined system go unstable?
* **What Happened:** Naive symmetric connections ($a_{12}=a_{21}=1$) actually make the system unstable! Instead, over 80 slow updates, the algorithm discovers **asymmetric couplings** (`-1.312, +0.864, +0.328, -0.561`) that keep stability margins completely safe while cutting the overall state-and-effort penalty by **26.2%** (from `1.2607` down to `0.9310`).

![Paper Fig. 1: Linear Ghost Circuit learning curve over 80 updates](figures/paper_fig1_linear_coupling.png)

---

### Experiment 2: A Single Joint Catching the Wake's Rhythm (Section VIII)
* **The Setup:** Before building a whole fish, consider **just one hinged fin** with inertia $I$, spring stiffness $k$, and damping $c$, sitting in a vortex wake pulsing at $f_s = 1.5\text{ Hz}$ ($\Omega_s = 2\pi f_s$).
* **The Playground Swing Analogy:** If you push a playground swing at 1.5 cycles per second, you transfer the most energy when the swing's natural springiness matches that exact rhythm (**resonance**, $k = I\Omega_s^2 \approx 0.178\text{ N}\cdot\text{m/rad}$).
* **What Happens When the River Gets Noisier?** Using exact FPK math (Eq. 89), the author solves for the power absorbed from the wake under different amounts of vortex timing jitter ($D_\gamma$, "phase diffusion"). A steady rhythm gives a tall, sharp resonance peak; noisier vortex timing flattens and widens that peak. *(Note: At steady state, this single joint just dissipates that absorbed power in its damper—it doesn't automatically create forward swimming thrust!)*

![Reconstructed Paper Fig. 4 from Eq. 89: Single-joint wake power resonance](figures/beginner_fig3_wake_resonance.png)

---

### Experiment 3: The 4-Link Robot Fish in a Swirling Stream (Sections IV–VII & IX)
Now everything comes together in `fish_fpk_simulation.py`:
* **The Robot Body:** 4 equal rigid links (`7.5 cm` and `80 g` each; `30 cm` total length) joined by **3 movable hinges** (Neck, Waist, Tail). The fish floats freely in 2D water—**no tether, no invisible string holding its head!**
* **The Swirling River:** Mean flow $U_0 = 0.08\text{ m/s}$ plus a travelling wave of cross-stream vortex gusts ($0.22\text{ m/s}$ amplitude) whose shedding frequency varies randomly around $1.3\text{ Hz}$ ($\pm 12\%$) and whose timing jitters randomly ($D_\gamma = 0.15\text{ rad}^2/\text{s}$).
* **The Fixed "Brain" (Controller):** Every joint has a small motor running the *exact same* simple sine-wave swimming rhythm with basic left/right heading correction. **This controller is never upgraded or retrained.**
* **What Changes:** Only **6 physical body numbers**—the 3 spring stiffnesses ($k_1, k_2, k_3$) and 3 damping values ($c_1, c_2, c_3$), all starting from identical uniform values ($k_i = 0.065$, $c_i = 0.010$).
* **What Counts as Success?** Over a 4-second swim, stay within `25 cm` of the target station `(0, 0)`, never bend any joint past `1.2 rad` ($\approx 69^\circ$), and minimize positive mechanical motor work.

![Summary of what the 4-link fish learned and its test scoreboard](figures/beginner_fig4_fish_anatomy_results.png)

#### Look at the Cool Anatomy the Fish Discovered!
After just **16 body-update steps** (Paper Fig. 5 below), the originally uniform fish evolved a distinct front-to-back body plan:
1. **Stiff Front & Mid-Body ($k_1, k_2$: `0.065 → 0.120 N·m/rad`):** Anchors the head against incoming cross-currents so the fish doesn't get folded over or knocked off heading.
2. **Shock-Absorbing Waist ($c_2$: `0.010 → 0.018 N·m·s/rad`):** Dampens violent mid-body oscillations.
3. **Soft, Whippy Tail ($k_3$: `0.065 → 0.044`, $c_3$: `0.010 → 0.0015`):** Lets the tail flex freely with minimal internal friction!

![Paper Fig. 5: Training cost and learned joint stiffnesses and dampings over 16 updates](figures/paper_fig5_fish_learning.png)

When tested on **64 brand-new random river trials** it had never seen during training (Table I & Paper Fig. 6):

| Metric (64 Unseen Trials) | Coherent Swirling Wake (Target Environment) | Disrupted/Scrambled Wake (Control Test) |
| :--- | :--- | :--- |
| **Total Behavioural Cost** | `0.2516 → 0.2018` (**-19.8%**) | `0.2067 → 0.1844` (**-10.8%**) |
| **Positive Motor Work (Battery Effort)** | `0.0851 J → 0.0587 J` (**-31.1%!**) | `0.0745 J → 0.0514 J` (**-31.0%**) |
| **Peak Drift Error from Target** | `21.5 cm → 20.1 cm` (Better) | `19.5 cm → 19.7 cm` (Unchanged) |
| **Station-Holding Success Rate** | **`68.75% → 87.50%` (+18.75 pts!)** | `92.19% → 92.19%` (+0.0 pts) |

![Paper Fig. 6: Held-out validation bars comparing Coherent vs. Disrupted wake](figures/paper_fig6_validation_bars.png)

---

## 6. Scientific Honesty: What the Paper *Doesn't* Claim (And Why!)

One of the strongest features of this paper is its **rigorous scientific honesty** (Sections IX-B, X, and XI). Many robotics papers stop as soon as they see "-31% energy!" and claim the robot is harvesting free energy from vortices. Here, the author runs a **Disrupted Wake Control Test**—cranking vortex timing noise up 200× ($D_\gamma = 30\text{ rad}^2/\text{s}$) to destroy the rhythm of the vortices—and points out two crucial facts:

* **Caveat 1 — Not Pure "Free Vortex Energy Harvesting" Yet:** Even when the vortex timing was completely scrambled ("Disrupted wake"), the learned body *still* reduced motor work by ~31%, and the net mechanical work done by water on the fish remained slightly negative (`-0.0094 J` to `-0.0106 J`). Why? Because a stiffer front and whippy tail *also* help the fish execute its own swimming motion with less internal spring-fighting! However, **station-holding success** improved **only** in the coherent swirling wake (`+18.75%` vs `0%`), showing a genuine wake-specific behavioral advantage.
* **Caveat 2 — Simplified 1-Way Water Physics in the Demo:** Although Section V writes down the full two-way Navier–Stokes fluid equations, running full 3D fluid CFD inside a learning loop is super expensive. So the numerical demo in Section IX uses a simplified **kinematic travelling-wave wake + quadratic drag model** (water pushes the fish, but the fish doesn't alter the whirlpools behind it, and added-mass/reactive lift forces aren't included).
* **How to Prove a Real Physical Ghost Circuit Next (Section X):** The author proposes an explicit **"Ghost Circuit Score"** ($\Gamma_{\mathcal{B}}$, Eq. 100):
  $$\Gamma_{\mathcal{B}}(\theta) = \Pr(\text{Success} \mid \text{Coherent Wake}) - \Pr(\text{Success} \mid \text{Matched Scrambled Control})$$
  To definitively prove a physical Ghost Circuit, future 3D fluid simulations (Table II) or real water-channel robot experiments must show that the adapted body's advantage *selectively disappears* when the coherent vortex timing is scrambled.

---

## 7. Quick Novice Glossary (Translating Paper Jargon to Plain English)

| Term / Symbol in Paper | Plain-English Translation |
| :--- | :--- |
| **Ghost Circuit (GC)** | A temporary, helpful partnership that emerges between a robot's body and its environment (like swirling water) without permanent wiring, simply because the body's physical properties are well-tuned. |
| **Morphology ($\theta$)** | The physical mechanical makeup of the body—specifically the joint spring stiffnesses ($k_i$) and shock-absorber dampings ($c_i$). |
| **Stochastic / Wiener Process ($W_t$)** | Continuous random jitter (noise), used to model unpredictable fluctuations in river vortices. |
| **Drift ($F$) & Diffusion ($D$)** | **Drift** is the average direction physics pushes the system; **Diffusion** is how fast randomness spreads out uncertainty. |
| **Fokker–Planck Equation (FPK)** | A PDE (Eq. 8) that predicts how an entire *probability cloud* $p(z,t)$ flows and spreads forward in time, rather than tracking just one noisy run. |
| **Adjoint Field ($h(z,t)$)** | "Expected future trouble" (Eq. 20)—a backward-in-time map calculating how much penalty the robot is expected to accumulate starting from state $z$ at time $t$. |
| **Hurwitz Matrix / Spectral Abscissa $\alpha(M)$** | Engineering test for **stability**: all eigenvalues have negative real parts ($\alpha < 0$), meaning disturbances die out instead of exploding into violent oscillations. |
| **Torsional Stiffness ($k_i$) & Damping ($c_i$)** | Rotational springiness (how hard a joint pulls back toward straight) and rotational friction (how much a joint resists fast bending). |
| **Phase Diffusion ($D_\gamma$)** | How irregular the vortex rhythm is. $D_\gamma = 0$ is a perfect metronome; large $D_\gamma$ means vortices arrive at unpredictable times. |
| **Positive Actuator Work ($P_{\text{act}}$)** | Mechanical energy actively spent by the joint motors pushing the joints (ignoring regenerative braking, since small hobby motors usually can't recharge the battery). |

---

## 8. Key Takeaways to Remember

1. **Intelligence isn't all in the software:** You can leave a robot's controller ("brain") completely unchanged and still cut motor work by **31%** and boost task success from **68.8% to 87.5%** purely by tuning its physical springs and dampers.
2. **Design for distributions, not single lucky runs:** Real environments are noisy. Fokker–Planck theory optimizes the *entire probability distribution* of how body and environment interact.
3. **Separate swimming time from learning time:** Keep physical body properties frozen *during* an encounter (fast clock), and update them *between* encounters based on behavioral feedback (slow clock).
4. **Always run a control test:** Comparing coherent vortices against scrambled vortices separates true environmental partnership ("Ghost Circuits") from generic mechanical efficiency.
