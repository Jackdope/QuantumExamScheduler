import streamlit as st
import pandas as pd
import pennylane as qml
from pennylane import numpy as np
import matplotlib.pyplot as plt
from itertools import combinations

st.set_page_config(page_title="Quantum Exam Scheduler", layout="wide")
st.title("🎓 Smart Exam Scheduler (Quantum + Classical)")

# ─────────────────────────────────────────
# INPUT SECTION
# ─────────────────────────────────────────
st.sidebar.header("⚙️ Configuration")

exams_input    = st.sidebar.text_input("Exams (comma separated)", "Math,Physics,CS,English")
rooms_input    = st.sidebar.text_input("Rooms", "R1,R2,R3")
slots_input    = st.sidebar.text_input("Time Slots", "9-10,10-11,11-12")
students_input = st.sidebar.text_input("Students per exam", "60,50,70,40")
capacity_input = st.sidebar.text_input("Room capacities", "80,60,50")

st.sidebar.markdown("---")
st.sidebar.subheader("🔗 Student Conflicts")
st.sidebar.caption("List pairs of exams that share students (exams that CANNOT be in the same slot).")
conflicts_input = st.sidebar.text_input(
    "Conflicting exam pairs (e.g. Math-Physics,CS-English)",
    "Math-Physics,CS-English,Math-CS"
)

mode = st.sidebar.selectbox(
    "Execution Mode",
    ["Classical (Fast)", "Quantum Optimization (QAOA)"]
)

qaoa_layers = st.sidebar.slider("QAOA Layers (depth)", 1, 4, 2) if "Quantum" in mode else 2
qaoa_steps  = st.sidebar.slider("Optimization Steps", 20, 100, 40) if "Quantum" in mode else 40

# ─────────────────────────────────────────
# MAIN BUTTON
# ─────────────────────────────────────────
if st.button("Generate Schedule 🚀", use_container_width=True):

    # --- Parse inputs ---
    exams         = [e.strip() for e in exams_input.split(",")]
    rooms         = [r.strip() for r in rooms_input.split(",")]
    timeslots     = [t.strip() for t in slots_input.split(",")]
    students_list = list(map(int, students_input.split(",")))
    capacity_list = list(map(int, capacity_input.split(",")))

    # --- Validation ---
    if len(exams) != len(students_list):
        st.error("❌ Number of exams and students entries must match.")
        st.stop()
    if len(rooms) != len(capacity_list):
        st.error("❌ Number of rooms and capacities must match.")
        st.stop()
    if len(timeslots) < 2:
        st.error("❌ Please provide at least 2 time slots for quantum scheduling to be meaningful.")
        st.stop()

    students_dict  = dict(zip(exams, students_list))
    room_capacity  = dict(zip(rooms, capacity_list))

    # Parse conflict pairs
    conflict_pairs = []
    for pair in conflicts_input.split(","):
        parts = pair.strip().split("-")
        if len(parts) == 2:
            a, b = parts[0].strip(), parts[1].strip()
            if a in exams and b in exams:
                conflict_pairs.append((a, b))

    n_exams = len(exams)
    n_slots  = len(timeslots)

    # ─────────────────────────────────────────
    # ⚛️  QUANTUM PATH — QAOA
    # ─────────────────────────────────────────
    if "Quantum" in mode:

        st.info("⚛️ Building conflict graph and running QAOA...")

        # ── Step 1: Build QUBO cost matrix ──────────────────────────────
        # Binary variable x[i, t] = 1 means exam i is assigned to slot t.
        # Total qubits = n_exams × n_slots  (one qubit per (exam, slot) pair)
        #
        # Two penalty terms encoded in the Hamiltonian:
        #   A) One-hot: each exam must appear in exactly ONE slot
        #      Cost += penalty * (sum_t x[i,t] - 1)^2  for each exam i
        #   B) Conflict: conflicting exams must NOT share a slot
        #      Cost += penalty * x[i,t] * x[j,t]       for each conflict edge (i,j) and each slot t

        n_qubits     = n_exams * n_slots
        A_penalty    = 5.0   # weight for one-hot constraint
        B_penalty    = 10.0  # weight for conflict constraint (higher = harder enforcement)

        # Map (exam_index, slot_index) → qubit index
        def qubit(i, t):
            return i * n_slots + t

        # Build PauliZ Hamiltonian coefficients
        # We use the substitution: x[i,t] = (1 - Z[i,t]) / 2
        # so Z = +1 → x = 0, Z = -1 → x = 1
        coeffs = []
        ops    = []

        def add_term(coeff, wire_list):
            """Add a ZZ...Z term to the Hamiltonian."""
            if len(wire_list) == 0:
                # constant — skip (doesn't affect optimization)
                return
            elif len(wire_list) == 1:
                coeffs.append(coeff)
                ops.append(qml.PauliZ(wire_list[0]))
            else:
                coeffs.append(coeff)
                obs = qml.PauliZ(wire_list[0])
                for w in wire_list[1:]:
                    obs = obs @ qml.PauliZ(w)
                ops.append(obs)

        # ── Penalty A: one-hot per exam ──────────────────────────────────
        # (sum_t x[i,t] - 1)^2 expanded using x = (1-Z)/2:
        # Each x[i,t]^2 term = x[i,t]  (since x is binary)
        # Cross terms x[i,t]*x[i,t'] contribute ZZ terms
        for i in range(n_exams):
            # Linear terms: -A/2 * Z[i,t]  (from expanding the square)
            for t in range(n_slots):
                add_term(-A_penalty / 2.0, [qubit(i, t)])
            # Quadratic cross terms: A/2 * Z[i,t]*Z[i,t']
            for t1, t2 in combinations(range(n_slots), 2):
                add_term(A_penalty / 2.0, [qubit(i, t1), qubit(i, t2)])

        # ── Penalty B: conflict edges ─────────────────────────────────────
        # x[i,t]*x[j,t] = (1-Z[i,t])/2 * (1-Z[j,t])/2
        #                = 1/4 - Z[i,t]/4 - Z[j,t]/4 + Z[i,t]*Z[j,t]/4
        for (e1, e2) in conflict_pairs:
            i = exams.index(e1)
            j = exams.index(e2)
            for t in range(n_slots):
                add_term(-B_penalty / 4.0, [qubit(i, t)])
                add_term(-B_penalty / 4.0, [qubit(j, t)])
                add_term( B_penalty / 4.0, [qubit(i, t), qubit(j, t)])

        # Assemble Hamiltonian
        if len(coeffs) == 0:
            st.warning("No conflict constraints found — QAOA has nothing to optimize. Adding dummy identity term.")
            coeffs = [0.0]
            ops    = [qml.Identity(0)]

        cost_h   = qml.Hamiltonian(coeffs, ops)
        mixer_h  = qml.Hamiltonian(
            [1.0] * n_qubits,
            [qml.PauliX(w) for w in range(n_qubits)]
        )

        # ── Step 2: QAOA Circuit ─────────────────────────────────────────
        dev = qml.device("default.qubit", wires=n_qubits)

        @qml.qnode(dev)
        def qaoa_circuit(params):
            # Equal superposition of all bitstrings
            for w in range(n_qubits):
                qml.Hadamard(wires=w)
            # Alternating cost and mixer layers
            for layer in range(qaoa_layers):
                gamma = params[layer, 0]
                beta  = params[layer, 1]
                # Cost layer: e^{-i * gamma * H_cost}
                qml.CommutingEvolution(cost_h, gamma)
                # Mixer layer: e^{-i * beta * H_mixer}
                for w in range(n_qubits):
                    qml.RX(2 * beta, wires=w)
            return qml.probs(wires=range(n_qubits))

        @qml.qnode(dev)
        def cost_circuit(params):
            for w in range(n_qubits):
                qml.Hadamard(wires=w)
            for layer in range(qaoa_layers):
                gamma = params[layer, 0]
                beta  = params[layer, 1]
                qml.CommutingEvolution(cost_h, gamma)
                for w in range(n_qubits):
                    qml.RX(2 * beta, wires=w)
            return qml.expval(cost_h)

        # ── Step 3: Optimize parameters ──────────────────────────────────
        params = np.random.uniform(0, np.pi, (qaoa_layers, 2), requires_grad=True)
        opt    = qml.AdamOptimizer(stepsize=0.1)
        cost_history = []

        progress = st.progress(0, text="Optimizing QAOA parameters...")
        for step in range(qaoa_steps):
            params, cost_val = opt.step_and_cost(cost_circuit, params)
            cost_history.append(float(cost_val))
            if (step + 1) % 5 == 0:
                progress.progress((step + 1) / qaoa_steps,
                                  text=f"Step {step+1}/{qaoa_steps} — cost: {cost_val:.4f}")
        progress.empty()

        # ── Step 4: Sample and decode the best bitstring ──────────────────
        probs       = qaoa_circuit(params)
        probs_np    = np.array(probs)
        best_idx    = int(np.argmax(probs_np))
        best_bits   = format(best_idx, f'0{n_qubits}b')

        # Decode: x[i,t] = bit at position qubit(i,t)
        quantum_assignment = {}   # exam_index → slot_index
        for i in range(n_exams):
            for t in range(n_slots):
                if best_bits[qubit(i, t)] == '1':
                    quantum_assignment[i] = t
                    break
            # If no slot assigned (all zeros for this exam), fall back to slot 0
            if i not in quantum_assignment:
                quantum_assignment[i] = 0

        # ── Step 5: Show quantum metrics ─────────────────────────────────
        col1, col2, col3 = st.columns(3)
        col1.metric("Qubits used", n_qubits)
        col2.metric("QAOA depth", qaoa_layers)
        col3.metric("Final cost", f"{cost_history[-1]:.4f}")

        # Cost convergence plot
        fig1, ax1 = plt.subplots(figsize=(6, 3))
        ax1.plot(cost_history, color="#7F77DD", linewidth=2)
        ax1.set_xlabel("Optimization step")
        ax1.set_ylabel("Cost (Hamiltonian expectation)")
        ax1.set_title("QAOA cost convergence")
        ax1.grid(True, alpha=0.3)
        fig1.tight_layout()
        st.pyplot(fig1)

        # Probability distribution (top 16 bitstrings)
        top_n    = min(16, len(probs_np))
        top_idx  = np.argsort(probs_np)[::-1][:top_n]
        top_prob = probs_np[top_idx]
        top_lbls = [format(int(i), f'0{n_qubits}b') for i in top_idx]

        fig2, ax2 = plt.subplots(figsize=(8, 3))
        bars = ax2.bar(range(top_n), top_prob, color="#1D9E75")
        bars[0].set_color("#D85A30")   # highlight the best
        ax2.set_xticks(range(top_n))
        ax2.set_xticklabels(top_lbls, rotation=45, ha='right', fontsize=8)
        ax2.set_ylabel("Probability")
        ax2.set_title(f"Top {top_n} bitstring probabilities  (red = selected solution)")
        fig2.tight_layout()
        st.pyplot(fig2)

        # Show decoded assignment
        st.subheader("🔬 Quantum slot assignment (decoded from best bitstring)")
        qa_df = pd.DataFrame([
            {"Exam": exams[i], "Assigned Slot": timeslots[quantum_assignment[i]]}
            for i in range(n_exams)
        ])
        st.dataframe(qa_df, use_container_width=True)

        # Check conflict violations
        violations = []
        for (e1, e2) in conflict_pairs:
            i, j = exams.index(e1), exams.index(e2)
            if quantum_assignment[i] == quantum_assignment[j]:
                violations.append(f"{e1} and {e2} both in slot {timeslots[quantum_assignment[i]]}")

        if violations:
            st.warning("⚠️ Conflict violations in quantum solution (QAOA is approximate — increase layers or steps):")
            for v in violations:
                st.write(f"  • {v}")
        else:
            st.success("✅ No conflict violations — quantum solution is feasible!")

        # Use quantum assignment for room allocation below
        exam_slot_map = {exams[i]: timeslots[quantum_assignment[i]] for i in range(n_exams)}

    # ─────────────────────────────────────────
    # 🧠 CLASSICAL PATH
    # ─────────────────────────────────────────
    else:
        # Simple greedy: assign each exam to the first slot with no conflict
        exam_slot_map = {}
        slot_usage    = {t: [] for t in timeslots}

        for exam in exams:
            assigned = False
            for t in timeslots:
                # Check conflict
                conflict = False
                for other in slot_usage[t]:
                    if (exam, other) in conflict_pairs or (other, exam) in conflict_pairs:
                        conflict = True
                        break
                if not conflict:
                    exam_slot_map[exam] = t
                    slot_usage[t].append(exam)
                    assigned = True
                    break
            if not assigned:
                # Force assign to last slot
                exam_slot_map[exam] = timeslots[-1]
                slot_usage[timeslots[-1]].append(exam)

    # ─────────────────────────────────────────
    # 🏫 ROOM ALLOCATION (shared by both paths)
    # ─────────────────────────────────────────
    schedule    = []
    unallocated = []

    # Track remaining capacity per (room, slot)
    room_remaining = {
        t: {r: room_capacity[r] for r in rooms}
        for t in timeslots
    }

    for exam in exams:
        assigned_slot = exam_slot_map[exam]
        remaining     = students_dict[exam]

        for r in rooms:
            if remaining <= 0:
                break
            avail = room_remaining[assigned_slot][r]
            if avail > 0:
                assign = min(avail, remaining)
                schedule.append({
                    "Exam":       exam,
                    "Room":       r,
                    "Time Slot":  assigned_slot,
                    "Students":   assign
                })
                room_remaining[assigned_slot][r] -= assign
                remaining -= assign

        if remaining > 0:
            unallocated.append({"Exam": exam, "Remaining Students": remaining})

    # ─────────────────────────────────────────
    # OUTPUT
    # ─────────────────────────────────────────
    st.markdown("---")
    st.subheader("📋 Final Schedule")
    df = pd.DataFrame(schedule)
    st.dataframe(df, use_container_width=True)

    # Summary table per slot
    st.subheader("📊 Slot Summary")
    summary = df.groupby(["Time Slot", "Exam"])["Students"].sum().reset_index()
    st.dataframe(summary, use_container_width=True)

    if unallocated:
        st.subheader("⚠️ Unallocated Students")
        st.dataframe(pd.DataFrame(unallocated), use_container_width=True)
    else:
        st.success("🎉 All students successfully allocated!")