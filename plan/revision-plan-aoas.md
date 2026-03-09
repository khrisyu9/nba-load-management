# AOAS Revision Plan — NBA Load Management

## Advisor Feedback Summary (Prof. Guanyu Hu, 2026-03-08)

Target journal upgraded: **JQAS → Annals of Applied Statistics (AOAS)**

Four high-level directives:
1. **Paradox Hook**: Lead with the NBA load management debate + paradox (more playing → less injury)
2. **Integrated Causal+Survival**: Unify WCE+IPW into a Marginal Structural Piecewise-Exponential Model (MS-PEM)
3. **Formal DAG**: Prominent longitudinal DAG showing time-varying confounding + selection bias
4. **Real-World Application**: Contrast biased vs corrected estimates → actionable policy implications

---

## Phase 1: New Modeling Code (MS-PEM)

### Task 1.1: Marginal Structural PEM Implementation
- [ ] Create `src/models/mspem.py` — unified IPW-weighted PAMM+WCE
- [ ] Time-varying IPW weights: P(play_t | history_t) at each game
- [ ] Stabilized weights with truncation
- [ ] Fit PAMM+WCE with IPW weights → the MS-PEM
- [ ] Extract corrected weight function w*(l) from MS-PEM

### Task 1.2: Enhanced Longitudinal DAG
- [ ] Update `src/models/causal_dag.py` with time-indexed DAG
- [ ] Show L_t → A_t → Y_{t+1} structure (exposure → selection → outcome)
- [ ] Clearly show time-varying confounding

### Task 1.3: Comparison Analysis
- [ ] Side-by-side naive vs MS-PEM weight functions
- [ ] Side-by-side hazard surfaces
- [ ] Table: corrected vs uncorrected HRs with shift magnitudes

---

## Phase 2: Notebook & Figures

### Task 2.1: New notebook `10_marginal_structural.ipynb`
- [ ] Run full MS-PEM pipeline
- [ ] Generate comparison figures
- [ ] Compute corrected rest-day thresholds

### Task 2.2: Publication Figures
- [ ] fig_longitudinal_dag.png — time-indexed DAG
- [ ] fig_naive_vs_mspem_weights.png — side-by-side weight functions
- [ ] fig_naive_vs_mspem_surface.png — hazard surface comparison
- [ ] fig_policy_contrast.png — practical rest threshold differences

---

## Phase 3: Paper Rewriting

### Task 3.1: New Narrative Structure
**Current**: Methods → Results → Causal Analysis (separate)
**Revised**: DAG + Causal Framework → Naive Models → Paradox → MS-PEM → Policy

Proposed section outline:
1. Introduction (paradox hook from sentence 1)
2. Causal Framework (DAG, healthy-worker, MS-PEM theory)
3. Data
4. Methods (Cox → PAMM → WCE → MS-PEM as unified hierarchy)
5. Results (naive → paradox → corrected → contrast)
6. Policy Implications (corrected estimates for NBA)
7. Discussion
8. Conclusion

### Task 3.2: Title & Abstract Revision
- Title: emphasize paradox + causal correction
- Abstract: lead with paradox, end with policy implication

### Task 3.3: Methods Integration
- Move DAG to early in Methods (before any models)
- Present MS-PEM as the *goal*, naive models as steps toward it
- Mathematical formulation: g-computation + IPW + PEM

### Task 3.4: Results Rewrite
- Present naive WCE → surprise negative weights → DAG explanation → MS-PEM correction
- Key comparison table: naive vs corrected HRs

### Task 3.5: AOAS Formatting
- Check AOAS submission guidelines
- Double-spaced, appropriate template

---

## Phase 4: Quality Assurance

### Task 4.1: Self-review checklist
### Task 4.2: Anti-AI writing pass
### Task 4.3: Citation verification
### Task 4.4: LaTeX compilation check

---

## Execution Order

1. Phase 1 (code) → Phase 2 (analysis) → Phase 3 (writing) → Phase 4 (QA)
2. Within each phase, tasks are sequential except where noted
