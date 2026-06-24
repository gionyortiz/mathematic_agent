"""Tests for Gradient Descent Expert"""

import pytest
import math
from src.math_agent.expert.gradient_descent.expert import GradientDescentExpert, GradientDescentProblem


@pytest.fixture
def expert():
    """Create expert instance."""
    return GradientDescentExpert()


class TestGradientDescentMatches:
    """Test intent matching."""

    def test_matches_batch_gradient(self, expert):
        assert expert.matches("batch gradient descent")
        assert expert.matches("What is batch GD?")

    def test_matches_sgd(self, expert):
        assert expert.matches("stochastic gradient descent")
        assert expert.matches("SGD explained")

    def test_matches_learning_rate(self, expert):
        assert expert.matches("learning rate decay")
        assert expert.matches("what is a learning rate?")

    def test_matches_optimizer(self, expert):
        assert expert.matches("adam optimizer")
        assert expert.matches("compare adam vs sgd")

    def test_matches_momentum(self, expert):
        assert expert.matches("momentum accumulation")

    def test_does_not_match_unrelated(self, expert):
        assert not expert.matches("what is topology?")


class TestBatchGDUpdate:
    """Test batch gradient descent update."""

    def test_parse_batch_gd(self, expert):
        query = "batch gradient descent with theta=[1.0, 2.0], gradient=[0.1, 0.2], learning rate=0.01"
        problem = expert.parse(query)
        assert problem is not None
        assert problem.kind == "batch_gd_update"
        assert problem.params["theta"] == [1.0, 2.0]
        assert problem.params["gradient"] == [0.1, 0.2]
        assert problem.params["learning_rate"] == 0.01

    def test_solve_batch_gd(self, expert):
        query = "batch gradient descent with theta=[1.0, 2.0], gradient=[0.1, 0.2], learning rate=0.01"
        problem = expert.parse(query)
        answer = expert.solve(problem)

        # Expected: θ_new = [1.0 - 0.01*0.1, 2.0 - 0.01*0.2] = [0.999, 1.998]
        expected_theta = [0.999, 1.998]
        assert answer.result["theta_new"] == expected_theta

    def test_verify_batch_gd(self, expert):
        query = "batch gradient descent with theta=[1.0, 2.0], gradient=[0.1, 0.2], learning rate=0.01"
        problem = expert.parse(query)
        answer = expert.solve(problem)
        assert expert.verify(problem, answer)

    def test_batch_gd_larger_step(self, expert):
        query = "theta=[0.5, 1.5], gradient=[0.5, 0.3], alpha=0.1"
        problem = expert.parse(query)
        if problem:
            answer = expert.solve(problem)
            # θ_new = [0.5 - 0.1*0.5, 1.5 - 0.1*0.3] = [0.45, 1.47]
            assert answer.result["theta_new"] == [0.45, 1.47]


class TestConvergenceCheck:
    """Test convergence checking."""

    def test_parse_convergence(self, expert):
        query = "is the gradient norm 0.0005 converged with threshold 0.001?"
        problem = expert.parse(query)
        assert problem is not None
        assert problem.kind == "convergence_check"

    def test_converged(self, expert):
        query = "gradient norm = 0.0005, epsilon = 0.001"
        problem = expert.parse(query)
        answer = expert.solve(problem)
        assert answer.result["converged"] is True
        assert answer.result["status"] == "converged"

    def test_not_converged(self, expert):
        query = "gradient norm = 0.01, threshold = 0.001"
        problem = expert.parse(query)
        answer = expert.solve(problem)
        assert answer.result["converged"] is False
        assert answer.result["status"] == "not_converged"

    def test_verify_convergence(self, expert):
        query = "gradient norm = 0.0005, epsilon = 0.001"
        problem = expert.parse(query)
        answer = expert.solve(problem)
        assert expert.verify(problem, answer)


class TestLearningRateDecay:
    """Test learning rate decay schedules."""

    def test_parse_decay(self, expert):
        query = "learning rate decay with alpha_0=0.1, decay=0.01, time=10"
        problem = expert.parse(query)
        assert problem is not None
        assert problem.kind == "learning_rate_decay"

    def test_linear_decay(self, expert):
        query = "initial learning rate = 0.1, decay = 0.01, time = 10, linear scheme"
        problem = expert.parse(query)
        answer = expert.solve(problem)
        # α_t = 0.1 / (1 + 0.01*10) = 0.1 / 1.1 ≈ 0.0909
        expected_lr = 0.1 / 1.1
        assert abs(answer.result["lr_t"] - expected_lr) < 1e-6

    def test_exponential_decay(self, expert):
        query = "initial learning rate = 0.1, decay = 0.05, time = 20, exponential decay"
        problem = expert.parse(query)
        answer = expert.solve(problem)
        # α_t = 0.1 * exp(-0.05*20) = 0.1 * exp(-1)
        expected_lr = 0.1 * math.exp(-1)
        assert abs(answer.result["lr_t"] - expected_lr) < 1e-6

    def test_verify_decay(self, expert):
        query = "alpha_0 = 0.1, decay = 0.01, time = 10, linear"
        problem = expert.parse(query)
        answer = expert.solve(problem)
        assert expert.verify(problem, answer)


class TestMomentum:
    """Test momentum updates."""

    def test_parse_momentum(self, expert):
        query = "momentum update with beta=0.9, gradient=0.1, velocity_prev=0.05"
        problem = expert.parse(query)
        assert problem is not None
        assert problem.kind == "momentum_update"

    def test_momentum_calculation(self, expert):
        query = "beta = 0.9, gradient = 0.1, velocity = 0.05"
        problem = expert.parse(query)
        answer = expert.solve(problem)
        # v_t = 0.9 * 0.05 + 0.1 = 0.045 + 0.1 = 0.145
        expected_velocity = 0.9 * 0.05 + 0.1
        assert abs(answer.result["velocity_current"] - expected_velocity) < 1e-6

    def test_high_momentum(self, expert):
        query = "beta = 0.95, gradient = 0.2, velocity_prev = 0.1"
        problem = expert.parse(query)
        answer = expert.solve(problem)
        # v_t = 0.95 * 0.1 + 0.2 = 0.095 + 0.2 = 0.295
        assert abs(answer.result["velocity_current"] - 0.295) < 1e-6
        assert answer.result["acceleration"] == "yes"

    def test_verify_momentum(self, expert):
        query = "beta = 0.9, gradient = 0.1, velocity_prev = 0.05"
        problem = expert.parse(query)
        answer = expert.solve(problem)
        assert expert.verify(problem, answer)


class TestAdam:
    """Test Adam optimizer."""

    def test_parse_adam(self, expert):
        query = "Adam optimizer with beta1=0.9, beta2=0.999, learning rate=0.001"
        problem = expert.parse(query)
        assert problem is not None
        assert problem.kind == "adam_info"

    def test_adam_solve(self, expert):
        query = "Adam with beta1=0.9, beta2=0.999, alpha=0.001"
        problem = expert.parse(query)
        answer = expert.solve(problem)
        assert answer.result["optimizer"] == "adam"
        assert answer.result["beta1"] == 0.9
        assert answer.result["beta2"] == 0.999


class TestRMSprop:
    """Test RMSprop optimizer."""

    def test_parse_rmsprop(self, expert):
        query = "RMSprop with decay=0.99, learning rate=0.01"
        problem = expert.parse(query)
        assert problem is not None
        assert problem.kind == "rmsprop_info"

    def test_rmsprop_solve(self, expert):
        query = "RMSprop decay=0.99, learning rate=0.01"
        problem = expert.parse(query)
        answer = expert.solve(problem)
        assert answer.result["optimizer"] == "rmsprop"
        assert answer.result["decay_rate"] == 0.99


class TestOptimizerComparison:
    """Test optimizer comparison."""

    def test_parse_comparison(self, expert):
        query = "compare adam versus sgd"
        problem = expert.parse(query)
        assert problem is not None
        assert problem.kind == "optimizer_comparison"

    def test_sgd_vs_adam(self, expert):
        query = "compare sgd vs adam"
        problem = expert.parse(query)
        answer = expert.solve(problem)
        assert "sgd" in answer.result["comparison"].lower() or "adam" in answer.result["comparison"].lower()

    def test_adam_vs_rmsprop(self, expert):
        query = "adam versus rmsprop difference"
        problem = expert.parse(query)
        answer = expert.solve(problem)
        assert "adam" in answer.result["comparison"].lower() or "rmsprop" in answer.result["comparison"].lower()


class TestRelevantKnowledge:
    """Test knowledge retrieval."""

    def test_batch_gd_knowledge(self, expert):
        query = "theta=[1.0], gradient=[0.1], learning rate=0.01"
        problem = expert.parse(query)
        knowledge = expert.relevant_knowledge(problem)
        assert "batch_gradient_descent" in knowledge or "learning_rate" in knowledge

    def test_convergence_knowledge(self, expert):
        query = "gradient norm = 0.001, threshold = 0.01"
        problem = expert.parse(query)
        knowledge = expert.relevant_knowledge(problem)
        assert "convergence" in knowledge or "gradient_norm" in knowledge


class TestExplain:
    """Test explanation generation."""

    def test_batch_gd_explanation(self, expert):
        query = "theta=[0.5], gradient=[0.2], alpha=0.05"
        problem = expert.parse(query)
        answer = expert.solve(problem)
        explanation = expert.explain(problem, answer)
        assert explanation is not None
        assert len(explanation) > 0

    def test_adam_explanation(self, expert):
        query = "Adam optimizer"
        problem = expert.parse(query)
        answer = expert.solve(problem)
        explanation = expert.explain(problem, answer)
        assert "Adam" in explanation or "adam" in explanation.lower()
