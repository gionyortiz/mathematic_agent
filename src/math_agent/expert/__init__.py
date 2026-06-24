"""Expert modules: deep, self-contained mathematical subsystems.

Each expert wraps a single domain with the full brain pipeline:
``parse -> solve -> verify -> explain -> remember``.

This package is the new architecture: every domain becomes a complete
expert module (knowledge base + parser + solver + verifier + explainer +
memory + worked examples) instead of a thin wrapper.
"""

from __future__ import annotations

from .base import ExpertModule, ExpertResult, Memory, Step
from .arithmetic import ArithmeticExpert
from .algebra import AlgebraExpert
from .algebraic_combinatorics import AlgebraicCombinatoricsExpert
from .algebraic_geometry import AlgebraicGeometryExpert
from .algebraic_number_theory import AlgebraicNumberTheoryExpert
from .algebraic_topology import AlgebraicTopologyExpert
from .analysis import AnalysisExpert
from .analytic_number_theory import AnalyticNumberTheoryExpert
from .analytic_trigonometry import AnalyticTrigonometryExpert
from .applied_mathematics import AppliedMathematicsExpert
from .astrodynamics import AstrodynamicsExpert
from .asymptotic_analysis import AsymptoticAnalysisExpert
from .automata_theory import AutomataTheoryExpert
from .automated_reasoning import AutomatedReasoningExpert
from .axiomatic_set_theory import AxiomaticSetTheoryExpert
from .backpropagation_mathematics import BackpropagationMathematicsExpert
from .bayesian_probability import BayesianProbabilityExpert
from .bayesian_statistics import BayesianStatisticsExpert
from .bifurcation_theory import BifurcationTheoryExpert
from .bioinformatics_mathematics import BioinformaticsMathematicsExpert
from .biomathematics import BiomathematicsExpert
from .black_scholes_mathematics import BlackScholesMathematicsExpert
from .boolean_algebra import BooleanAlgebraExpert
from .advanced_algebra import AdvancedAlgebraExpert
from .affine_geometry import AffineGeometryExpert
from .ai_mathematics import AIMathematicsExpert
from .linear_algebra import LinearAlgebraExpert
from .number_theory import NumberTheoryExpert
from .combinatorics import CombinatoricsExpert
from .abstract_algebra import AbstractAlgebraExpert
from .acoustics_mathematics import AcousticsMathematicsExpert
from .actuarial_mathematics import ActuarialMathematicsExpert
from .geometry import GeometryExpert
from .analytic_geometry import AnalyticGeometryExpert
from .topology import TopologyExpert
from .calculus import CalculusExpert
from .calculus_of_variations import CalculusOfVariationsExpert
from .category_theory import CategoryTheoryExpert
from .celestial_mechanics import CelestialMechanicsExpert
from .chaos_theory import ChaosTheoryExpert
from .classical_mechanics_mathematics import ClassicalMechanicsMathematicsExpert
from .cognitive_mathematics import CognitiveMathematicsExpert
from .coding_theory import CodingTheoryExpert
from .combinatorial_optimization import CombinatorialOptimizationExpert
from .commutative_algebra import CommutativeAlgebraExpert
from .complex_analysis import ComplexAnalysisExpert
from .complex_geometry import ComplexGeometryExpert
from .convex_analysis import ConvexAnalysisExpert
from .convex_geometry import ConvexGeometryExpert
from .convex_optimization import ConvexOptimizationExpert
from .computability_theory import ComputabilityTheoryExpert
from .computational_geometry import ComputationalGeometryExpert
from .computational_mathematics import ComputationalMathematicsExpert
from .computer_algebra import ComputerAlgebraExpert
from .computational_number_theory import ComputationalNumberTheoryExpert
from .conditional_probability import ConditionalProbabilityExpert
from .computational_statistics import ComputationalStatisticsExpert
from .continuous_probability import ContinuousProbabilityExpert
from .continuum_mechanics import ContinuumMechanicsExpert
from .control_theory import ControlTheoryExpert
from .coordinate_geometry import CoordinateGeometryExpert
from .data_science_mathematics import DataScienceMathematicsExpert
from .decision_theory import DecisionTheoryExpert
from .deep_learning_mathematics import DeepLearningMathematicsExpert
from .delay_differential_equations import DelayDifferentialEquationsExpert
from .descriptive_statistics import DescriptiveStatisticsExpert
from .discrete_geometry import DiscreteGeometryExpert
from .discrete_mathematics import DiscreteMathematicsExpert
from .discrete_probability import DiscreteProbabilityExpert
from .distribution_theory import DistributionTheoryExpert
from .dimensional_analysis import DimensionalAnalysisExpert
from .dimensional_verification import DimensionalVerificationExpert
from .diophantine_equations import DiophantineEquationsExpert
from .difference_equations import DifferenceEquationsExpert
from .differential_algebra import DifferentialAlgebraExpert
from .differential_algebraic_equations import DifferentialAlgebraicEquationsExpert
from .differential_calculus import DifferentialCalculusExpert
from .differential_geometry import DifferentialGeometryExpert
from .differential_equations import DifferentialEquationsExpert
from .differential_topology import DifferentialTopologyExpert
from .digital_signal_processing import DigitalSignalProcessingExpert
from .docking_mathematics import DockingMathematicsExpert
from .dynamic_programming import DynamicProgrammingExpert
from .dynamical_systems import DynamicalSystemsExpert
from .econometrics import EconometricsExpert
from .elliptic_curves import EllipticCurvesExpert
from .elliptic_geometry import EllipticGeometryExpert
from .elasticity_theory import ElasticityTheoryExpert
from .elementary_algebra import ElementaryAlgebraExpert
from .elementary_number_theory import ElementaryNumberTheoryExpert
from .electromagnetism_mathematics import ElectromagnetismMathematicsExpert
from .engineering_mathematics import EngineeringMathematicsExpert
from .enumerative_combinatorics import EnumerativeCombinatoricsExpert
from .epidemiological_mathematics import EpidemiologicalMathematicsExpert
from .ergodic_theory import ErgodicTheoryExpert
from .error_analysis import ErrorAnalysisExpert
from .error_bound_analysis import ErrorBoundAnalysisExpert
from .estimation_theory import EstimationTheoryExpert
from .euclidean_geometry import EuclideanGeometryExpert
from .euler_method import EulerMethodExpert
from .experimental_design import ExperimentalDesignExpert
from .exterior_algebra import ExteriorAlgebraExpert
from .finite_fields import FiniteFieldsExpert
from .finite_difference_methods import FiniteDifferenceMethodsExpert
from .finite_element_methods import FiniteElementMethodsExpert
from .finite_volume_methods import FiniteVolumeMethodsExpert
from .fluid_dynamics_mathematics import FluidDynamicsMathematicsExpert
from .formal_language_theory import FormalLanguageTheoryExpert
from .formal_verification import FormalVerificationExpert
from .fourier_analysis import FourierAnalysisExpert
from .fourier_transform import FourierTransformExpert
from .extremal_combinatorics import ExtremalCombinatoricsExpert
from .fast_fourier_transform import FastFourierTransformExpert
from .fractal_geometry import FractalGeometryExpert
from .functional_analysis import DOMAIN_NAME as FunctionalAnalysisDomainName
from .functional_analysis import FunctionalAnalysisExpert
from .fractional_calculus import FractionalCalculusExpert
from .fracture_mechanics import FractureMechanicsExpert
from .frequentist_statistics import FrequentistStatisticsExpert
from .fuzzy_logic import FuzzyLogicExpert
from .galois_theory import GaloisTheoryExpert
from .game_theory import GameTheoryExpert
from .group_theory import GroupTheoryExpert
from .graph_theory import GraphTheoryExpert
from .harmonic_analysis import HarmonicAnalysisExpert
from .hash_mathematics import HashMathematicsExpert
from .heat_transfer_mathematics import HeatTransferMathematicsExpert
from .homological_algebra import HomologicalAlgebraExpert
from .hyperbolic_geometry import HyperbolicGeometryExpert
from .hyperbolic_trigonometry import HyperbolicTrigonometryExpert
from .hypothesis_testing import HypothesisTestingExpert
from .guidance_mathematics import GuidanceMathematicsExpert
from .image_processing_mathematics import ImageProcessingMathematicsExpert
from .inferential_statistics import InferentialStatisticsExpert
from .information_geometry import InformationGeometryExpert
from .information_theory import InformationTheoryExpert
from .insurance_mathematics import InsuranceMathematicsExpert
from .integer_programming import IntegerProgrammingExpert
from .integral_calculus import IntegralCalculusExpert
from .integral_equations import IntegralEquationsExpert
from .integral_geometry import IntegralGeometryExpert
from .intermediate_algebra import IntermediateAlgebraExpert
from .interval_arithmetic import IntervalArithmeticExpert
from .inverse_fourier_transform import InverseFourierTransformExpert
from .keplerian_mechanics import KeplerianMechanicsExpert
from .knot_theory import KnotTheoryExpert
from .laplace_transform import LaplaceTransformExpert
from .lambda_calculus import LambdaCalculusExpert
from .lattice_based_cryptography import LatticeBasedCryptographyExpert
from .lattice_theory import LatticeTheoryExpert
from .leapfrog_integration import LeapfrogIntegrationExpert
from .logistic_regression import LogisticRegressionExpert
from .loss_functions import LossFunctionsExpert
from .low_dimensional_topology import LowDimensionalTopologyExpert
from .machine_learning_mathematics import MachineLearningMathematicsExpert
from .markov_chains import MarkovChainsExpert
from .manifold_theory import ManifoldTheoryExpert
from .martingales import MartingalesExpert
from .modal_logic import ModalLogicExpert
from .measure_theoretic_probability import MeasureTheoreticProbabilityExpert
from .measure_theory import MeasureTheoryExpert
from .mission_design_mathematics import MissionDesignMathematicsExpert
from .matrix_algebra import MatrixAlgebraExpert
from .mathematical_biology import MathematicalBiologyExpert
from .mathematical_economics import MathematicalEconomicsExpert
from .mathematical_logic import MathematicalLogicExpert
from .mathematical_physics import MathematicalPhysicsExpert
from .mathematical_statistics import MathematicalStatisticsExpert
from .hamiltonian_mechanics import HamiltonianMechanicsExpert
from .gravity_assist_mathematics import GravityAssistMathematicsExpert
from .gradient_descent import GradientDescentExpert
from .general_topology import GeneralTopologyExpert
from .geometric_algebra import GeometricAlgebraExpert
from .geometric_number_theory import GeometricNumberTheoryExpert
from .geometric_topology import GeometricTopologyExpert
from .field_theory import FieldTheoryExpert
from .filtering_theory import FilteringTheoryExpert
from .financial_mathematics import FinancialMathematicsExpert
from .numerical_methods import NumericalMethodsExpert
from .probability import ProbabilityExpert
from .statistics import StatisticsExpert
from .orbital_mechanics import OrbitalMechanicsExpert
from .cryptography import CryptographyExpert
from .orbit_propagator import OrbitPropagatorExpert
from .nbody import NBodyExpert

__all__ = [
    "ExpertModule",
    "ExpertResult",
    "Memory",
    "Step",
    "ArithmeticExpert",
    "AlgebraExpert",
    "AlgebraicCombinatoricsExpert",
    "AlgebraicGeometryExpert",
    "AlgebraicNumberTheoryExpert",
    "AlgebraicTopologyExpert",
    "AnalysisExpert",
    "AnalyticNumberTheoryExpert",
    "AnalyticTrigonometryExpert",
    "AppliedMathematicsExpert",
    "AstrodynamicsExpert",
    "AsymptoticAnalysisExpert",
    "AutomataTheoryExpert",
    "AutomatedReasoningExpert",
    "AxiomaticSetTheoryExpert",
    "BackpropagationMathematicsExpert",
    "BayesianProbabilityExpert",
    "BayesianStatisticsExpert",
    "BifurcationTheoryExpert",
    "BioinformaticsMathematicsExpert",
    "BiomathematicsExpert",
    "BlackScholesMathematicsExpert",
    "BooleanAlgebraExpert",
    "AdvancedAlgebraExpert",
    "AffineGeometryExpert",
    "AIMathematicsExpert",
    "LinearAlgebraExpert",
    "NumberTheoryExpert",
    "CombinatoricsExpert",
    "AbstractAlgebraExpert",
    "AcousticsMathematicsExpert",
    "ActuarialMathematicsExpert",
    "GeometryExpert",
    "AnalyticGeometryExpert",
    "TopologyExpert",
    "CalculusExpert",
    "CalculusOfVariationsExpert",
    "CategoryTheoryExpert",
    "CelestialMechanicsExpert",
    "ChaosTheoryExpert",
    "ClassicalMechanicsMathematicsExpert",
    "CognitiveMathematicsExpert",
    "CodingTheoryExpert",
    "CombinatorialOptimizationExpert",
    "CommutativeAlgebraExpert",
    "ComplexAnalysisExpert",
    "ComplexGeometryExpert",
    "ConvexAnalysisExpert",
    "ConvexGeometryExpert",
    "ConvexOptimizationExpert",
    "ComputabilityTheoryExpert",
    "ComputationalGeometryExpert",
    "ComputationalMathematicsExpert",
    "ComputerAlgebraExpert",
    "ComputationalNumberTheoryExpert",
    "ConditionalProbabilityExpert",
    "ComputationalStatisticsExpert",
    "ContinuousProbabilityExpert",
    "ContinuumMechanicsExpert",
    "ControlTheoryExpert",
    "CoordinateGeometryExpert",
    "DataScienceMathematicsExpert",
    "DecisionTheoryExpert",
    "DeepLearningMathematicsExpert",
    "DelayDifferentialEquationsExpert",
    "DescriptiveStatisticsExpert",
    "DiscreteGeometryExpert",
    "DiscreteMathematicsExpert",
    "DiscreteProbabilityExpert",
    "DistributionTheoryExpert",
    "DimensionalAnalysisExpert",
    "DimensionalVerificationExpert",
    "DiophantineEquationsExpert",
    "DifferenceEquationsExpert",
    "DifferentialAlgebraExpert",
    "DifferentialAlgebraicEquationsExpert",
    "DifferentialCalculusExpert",
    "DifferentialGeometryExpert",
    "DifferentialEquationsExpert",
    "DifferentialTopologyExpert",
    "DigitalSignalProcessingExpert",
    "DockingMathematicsExpert",
    "DynamicProgrammingExpert",
    "DynamicalSystemsExpert",
    "EconometricsExpert",
    "EllipticCurvesExpert",
    "EllipticGeometryExpert",
    "ElasticityTheoryExpert",
    "ElementaryAlgebraExpert",
    "ElementaryNumberTheoryExpert",
    "ElectromagnetismMathematicsExpert",
    "EngineeringMathematicsExpert",
    "EnumerativeCombinatoricsExpert",
    "EpidemiologicalMathematicsExpert",
    "ErgodicTheoryExpert",
    "ErrorAnalysisExpert",
    "ErrorBoundAnalysisExpert",
    "EstimationTheoryExpert",
    "EuclideanGeometryExpert",
    "EulerMethodExpert",
    "ExperimentalDesignExpert",
    "ExteriorAlgebraExpert",
    "FiniteFieldsExpert",
    "FiniteDifferenceMethodsExpert",
    "FiniteElementMethodsExpert",
    "FiniteVolumeMethodsExpert",
    "FluidDynamicsMathematicsExpert",
    "FormalLanguageTheoryExpert",
    "FormalVerificationExpert",
    "FourierAnalysisExpert",
    "FourierTransformExpert",
    "FractalGeometryExpert",
    "FunctionalAnalysisDomainName",
    "FunctionalAnalysisExpert",
    "FractionalCalculusExpert",
    "FractureMechanicsExpert",
    "FrequentistStatisticsExpert",
    "FuzzyLogicExpert",
    "GaloisTheoryExpert",
    "GameTheoryExpert",
    "GroupTheoryExpert",
    "GraphTheoryExpert",
    "HarmonicAnalysisExpert",
    "HashMathematicsExpert",
    "HeatTransferMathematicsExpert",
    "HomologicalAlgebraExpert",
    "HyperbolicGeometryExpert",
    "HyperbolicTrigonometryExpert",
    "HypothesisTestingExpert",
    "GuidanceMathematicsExpert",
    "ImageProcessingMathematicsExpert",
    "InferentialStatisticsExpert",
    "InformationGeometryExpert",
    "InformationTheoryExpert",
    "InsuranceMathematicsExpert",
    "IntegerProgrammingExpert",
    "IntegralCalculusExpert",
    "IntegralEquationsExpert",
    "IntegralGeometryExpert",
    "IntermediateAlgebraExpert",
    "IntervalArithmeticExpert",
    "InverseFourierTransformExpert",
    "KeplerianMechanicsExpert",
    "KnotTheoryExpert",
    "LaplaceTransformExpert",
    "LambdaCalculusExpert",
    "LatticeBasedCryptographyExpert",
    "LatticeTheoryExpert",
    "LeapfrogIntegrationExpert",
    "LogisticRegressionExpert",
    "LossFunctionsExpert",
    "LowDimensionalTopologyExpert",
    "MachineLearningMathematicsExpert",
    "MarkovChainsExpert",
    "ManifoldTheoryExpert",
    "MartingalesExpert",
    "ModalLogicExpert",
    "MeasureTheoreticProbabilityExpert",
    "MeasureTheoryExpert",
    "MissionDesignMathematicsExpert",
    "MatrixAlgebraExpert",
    "MathematicalBiologyExpert",
    "MathematicalEconomicsExpert",
    "MathematicalLogicExpert",
    "MathematicalPhysicsExpert",
    "MathematicalStatisticsExpert",
    "HamiltonianMechanicsExpert",
    "GravityAssistMathematicsExpert",
    "GradientDescentExpert",
    "GeneralTopologyExpert",
    "GeometricAlgebraExpert",
    "GeometricNumberTheoryExpert",
    "GeometricTopologyExpert",
    "ExtremalCombinatoricsExpert",
    "FastFourierTransformExpert",
    "FieldTheoryExpert",
    "FilteringTheoryExpert",
    "FinancialMathematicsExpert",
    "NumericalMethodsExpert",
    "ProbabilityExpert",
    "StatisticsExpert",
    "OrbitalMechanicsExpert",
    "CryptographyExpert",
    "OrbitPropagatorExpert",
    "NBodyExpert",
]



