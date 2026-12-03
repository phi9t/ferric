; One shared logit row and K > 1 trajectories. Prove the reduction for an
; arbitrary vocabulary coordinate in exact real arithmetic. Each check asks
; for a counterexample; all four must be unsatisfiable.
(set-logic QF_NRA)
(declare-const k Real)
(declare-const mean Real)
(declare-const reward Real)
(assert (> k 1))
(define-fun c () Real (/ (- mean reward) (- k 1)))

; (leave_one_out_mean - reward) / K is the centered coefficient.
(push)
(define-fun loo () Real (/ (- (* k mean) reward) (- k 1)))
(assert (distinct (/ (- loo reward) k) c))
(check-sat)
(pop)

; Prefix invariant: (K-1) * sum(c) = n * mean - sum(rewards).
; The empty prefix has n = reward sum = coefficient sum = 0.
(declare-const n Real)
(declare-const sum_r Real)
(declare-const sum_c Real)
(assert (= (* (- k 1) sum_c) (- (* n mean) sum_r)))
(push)
(assert (distinct (* (- k 1) (+ sum_c c))
                  (- (* (+ n 1) mean) (+ sum_r reward))))
(check-sat)
(pop)

; At the end all coefficients sum to zero, so the softmax term vanishes.
(push)
(assert (= n k))
(assert (= sum_r (* k mean)))
(assert (distinct sum_c 0))
(check-sat)
(pop)

; D is the serial log-softmax adjoint and W is the sum of coefficients for
; actions equal to this coordinate. D = W - p * sum_c holds at the empty
; prefix. Adding a draw preserves it, including when the action repeats.
(declare-const prob Real)
(declare-const w Real)
(declare-const d Real)
(declare-const sampled Bool)
(define-fun hit () Real (ite sampled 1 0))
(assert (= d (- w (* prob sum_c))))
(assert (distinct (+ d (* c (- hit prob)))
                  (- (+ w (* c hit)) (* prob (+ sum_c c)))))
(check-sat)
