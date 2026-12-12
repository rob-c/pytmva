"""Every option TMVA's methods declare: its name, its default and what TMVA says it is for.

A booked method's options are written out twice, in the weight file and in the standalone
class, in the order TMVA declares them - those this package has no use for too, for they are
part of what the file records. ``MethodBase``'s six come first, but for ``MLP``, whose base
class declares six of its own before them.
"""

from __future__ import annotations

import re
from typing import Any

__all__ = ["ARRAYS", "BASE", "OWN", "Declared", "declared", "typed"]

#: An option's name, its default as TMVA writes it - none where the method's own ``defaults``
#: say it - and its description.
Declared = tuple[str, "str | None", str]

#: The options that hold a value for each input variable.
ARRAYS = frozenset({"CutRangeMin", "CutRangeMax", "VarProp"})
#: How many of a method's own options come before ``MethodBase``'s.
AHEAD = {"MLP": 6}

#: ``MethodBase``'s options.
BASE: tuple[Declared, ...] = (
    (
        "V",
        "False",
        'Verbose output (short form of "VerbosityLevel" below - overrides the latter one)',
    ),
    ("VerbosityLevel", "Default", "Verbosity level"),
    (
        "VarTransform",
        "None",
        "List of variable transformations performed before training, e.g., "
        '"D_Background,P_Signal,G,N_AllClasses" for: "Decorrelation, PCA-transformation, '
        "Gaussianisation, Normalisation, each for the given class of events ('AllClasses' "
        "denotes all events of all classes, if no class indication is given, 'All' is "
        'assumed)"',
    ),
    ("H", "False", "Print method-specific help message"),
    ("CreateMVAPdfs", "False", "Create PDFs for classifier outputs (signal and background)"),
    (
        "IgnoreNegWeightsInTraining",
        "False",
        "Events with negative weights are ignored in the training (but are included for "
        "testing and performance evaluation)",
    ),
)

#: Each method's own options.
OWN: dict[str, tuple[Declared, ...]] = {
    "BDT": (
        ("NTrees", "800", "Number of trees in the forest"),
        ("MaxDepth", "3", "Max depth of the decision tree allowed"),
        (
            "MinNodeSize",
            "5%",
            "Minimum percentage of training events required in a leaf node (default: "
            "Classification: 5%, Regression: 0.2%)",
        ),
        (
            "nCuts",
            "20",
            "Number of grid points in variable range used in finding optimal cut in node splitting",
        ),
        (
            "BoostType",
            "AdaBoost",
            "Boosting type for the trees in the forest (note: AdaCost is still experimental)",
        ),
        ("AdaBoostR2Loss", "quadratic", "Type of Loss function in AdaBoostR2"),
        (
            "UseBaggedBoost",
            "False",
            "Use only a random subsample of all events for growing the trees in each boost "
            "iteration.",
        ),
        ("Shrinkage", "1.000000e+00", "Learning rate for BoostType=Grad algorithm"),
        ("AdaBoostBeta", "5.000000e-01", "Learning rate  for AdaBoost algorithm"),
        (
            "UseRandomisedTrees",
            "False",
            "Determine at each node splitting the cut variable only as the best out of a "
            "random subset of variables (like in RandomForests)",
        ),
        ("UseNvars", "16", "Size of the subset of variables used with RandomisedTree option"),
        (
            "UsePoissonNvars",
            "True",
            'Interpret "UseNvars" not as fixed number but as mean of a Poisson '
            "distribution in each split with RandomisedTree option",
        ),
        (
            "BaggedSampleFraction",
            "6.000000e-01",
            "Relative size of bagged event sample to original size of the data sample "
            "(used whenever bagging is used (i.e. UseBaggedBoost, Bagging,)",
        ),
        (
            "UseYesNoLeaf",
            "True",
            "Use Sig or Bkg categories, or the purity=S/(S+B) as classification of the "
            "leaf node -> Real-AdaBoost",
        ),
        (
            "NegWeightTreatment",
            "inverseboostnegweights",
            "How to treat events with negative weights in the BDT training (particular the "
            "boosting) : IgnoreInTraining;  Boost With inverse boostweight; Pair events "
            "with negative and positive weights in training sample and *annihilate* them "
            "(experimental!)",
        ),
        ("Css", "1.000000e+00", "AdaCost: cost of true signal selected signal"),
        ("Cts_sb", "1.000000e+00", "AdaCost: cost of true signal selected bkg"),
        ("Ctb_ss", "1.000000e+00", "AdaCost: cost of true bkg    selected signal"),
        ("Cbb", "1.000000e+00", "AdaCost: cost of true bkg    selected bkg "),
        (
            "NodePurityLimit",
            "5.000000e-01",
            "In boosting/pruning, nodes with purity > NodePurityLimit are signal; "
            "background otherwise.",
        ),
        ("SeparationType", "giniindex", "Separation criterion for node splitting"),
        ("RegressionLossFunctionBDTG", "huber", "Loss function for BDTG regression."),
        (
            "HuberQuantile",
            "7.000000e-01",
            "In the Huber loss function this is the quantile that separates the core from "
            "the tails in the residuals distribution.",
        ),
        ("DoBoostMonitor", "False", "Create control plot with ROC integral vs tree number"),
        ("UseFisherCuts", "False", "Use multivariate splits using the Fisher criterion"),
        (
            "MinLinCorrForFisher",
            "8.000000e-01",
            "The minimum linear correlation between two variables demanded for use in "
            "Fisher criterion in node splitting",
        ),
        (
            "UseExclusiveVars",
            "False",
            "Variables already used in fisher criterion are not anymore analysed "
            "individually for node splitting",
        ),
        (
            "DoPreselection",
            "False",
            "and and apply automatic pre-selection for 100% efficient signal (bkg) cuts "
            "prior to training",
        ),
        (
            "SigToBkgFraction",
            "1.000000e+00",
            "Sig to Bkg ratio used in Training (similar to NodePurityLimit, which cannot "
            "be used in real adaboost",
        ),
        (
            "PruneMethod",
            "nopruning",
            "Note: for BDTs use small trees (e.g.MaxDepth=3) and NoPruning:  Pruning: "
            "Method used for pruning (removal) of statistically insignificant branches ",
        ),
        ("PruneStrength", "0.000000e+00", "Pruning strength"),
        (
            "PruningValFraction",
            "5.000000e-01",
            "Fraction of events to use for optimizing automatic pruning.",
        ),
        (
            "SkipNormalization",
            "False",
            "Skip normalization at initialization, to keep expectation value of BDT output "
            "according to the fraction of events",
        ),
        ("nEventsMin", "0", "deprecated: Use MinNodeSize (in % of training events) instead"),
        (
            "UseBaggedGrad",
            "False",
            "deprecated: Use *UseBaggedBoost* instead:  Use only a random subsample of all "
            "events for growing the trees in each iteration.",
        ),
        (
            "GradBaggingFraction",
            "5.000000e-01",
            "deprecated: Use *BaggedSampleFraction* instead: Defines the fraction of "
            "events to be used in each iteration, e.g. when UseBaggedGrad=kTRUE. ",
        ),
        (
            "UseNTrainEvents",
            "0",
            "deprecated: Use *BaggedSampleFraction* instead: Number of randomly picked "
            "training events used in randomised (and bagged) trees",
        ),
        ("NNodesMax", "0", "deprecated: Use MaxDepth instead to limit the tree size"),
    ),
    "CrossValidation": (
        ("EncapsulatedMethodName", None, ""),
        ("EncapsulatedMethodTypeName", None, ""),
        ("NumFolds", None, "Number of folds to generate"),
        (
            "OutputEnsembling",
            None,
            "Combines output from contained methods. If None, no combination is performed. "
            "(default None)",
        ),
        ("SplitExpr", None, "The expression used to assign events to folds"),
    ),
    "Cuts": (
        (
            "FitMethod",
            None,
            "Minimisation Method (GA, SA, and MC are the primary methods to be used; the "
            "others have been introduced for testing purposes and are depreciated)",
        ),
        ("EffMethod", None, "Selection Method"),
        ("CutRangeMin", "-1.000000e+00", "Minimum of allowed cut range (set per variable)"),
        ("CutRangeMax", "-1.000000e+00", "Maximum of allowed cut range (set per variable)"),
        ("VarProp", "NotEnforced", "Categorisation of cuts"),
    ),
    "DL": (
        ("InputLayout", "0|0|0", "The Layout of the input"),
        ("BatchLayout", "0|0|0", "The Layout of the batch"),
        ("Layout", None, "Layout of the network."),
        (
            "ErrorStrategy",
            None,
            "Loss function: Mean squared error (regression) or cross entropy (binary "
            "classification).",
        ),
        ("WeightInitialization", None, "Weight initialization strategy"),
        ("RandomSeed", "0", "Random seed used for weight initialization and batch shuffling"),
        (
            "ValidationSize",
            "20%",
            "Part of the training data to use for validation. Specify as 0.2 or 20% to use "
            "a fifth of the data set as validation set. Specify as 100 to use exactly 100 "
            "events. (Default: 20%)",
        ),
        ("Architecture", None, "Which architecture to perform the training on."),
        ("TrainingStrategy", None, "Defines the training strategies."),
    ),
    "FDA": (
        ("Formula", None, "The discrimination formula"),
        ("ParRanges", None, "Parameter ranges"),
        ("FitMethod", None, "Optimisation Method"),
        ("Converger", "None", "FitMethod uses Converger to improve result"),
    ),
    "Fisher": (("Method", None, "Discrimination method"),),
    "KNN": (
        ("nkNN", None, "Number of k-nearest neighbors"),
        ("BalanceDepth", "6", "Binary tree balance depth"),
        ("ScaleFrac", None, "Fraction of events used to compute variable width"),
        ("SigmaFact", None, "Scale factor for sigma in Gaussian kernel"),
        ("Kernel", None, "Use polynomial (=Poln) or Gaussian (=Gaus) kernel"),
        ("Trim", None, "Use equal number of signal and background events"),
        ("UseKernel", None, "Use polynomial kernel weight"),
        ("UseWeight", None, "Use weight to count kNN events"),
        ("UseLDA", "False", "Use local linear discriminant - experimental feature"),
    ),
    "LD": (),
    "Likelihood": (
        ("TransformOutput", None, "Transform likelihood output by inverse sigmoid function"),
    ),
    "MLP": (
        ("NCycles", None, "Number of training cycles"),
        ("HiddenLayers", None, "Specification of hidden layer architecture"),
        ("NeuronType", None, "Neuron activation function type"),
        (
            "RandomSeed",
            "1",
            "Random seed for initial synapse weights (0 means unique seed for each run; "
            "default value '1')",
        ),
        (
            "EstimatorType",
            "CE",
            "MSE (Mean Square Estimator) for Gaussian Likelihood or CE(Cross-Entropy) for "
            "Bernoulli Likelihood",
        ),
        ("NeuronInputType", "sum", "Neuron input function type"),
        (
            "TrainingMethod",
            "BP",
            "Train with Back-Propagation (BP), BFGS Algorithm (BFGS), or Genetic Algorithm "
            "(GA - slower and worse)",
        ),
        ("LearningRate", "2.000000e-02", "ANN learning rate parameter"),
        ("DecayRate", "1.000000e-02", "Decay rate for learning parameter"),
        ("TestRate", None, "Test for overtraining performed at each #th epochs"),
        (
            "EpochMonitoring",
            "False",
            "Provide epoch-wise monitoring plots according to TestRate (caution: causes "
            "big ROOT output file!)",
        ),
        (
            "Sampling",
            "1.000000e+00",
            "Only 'Sampling' (randomly selected) events are trained each epoch",
        ),
        (
            "SamplingEpoch",
            "1.000000e+00",
            "Sampling is used for the first 'SamplingEpoch' epochs, afterwards, all events "
            "are taken for training",
        ),
        (
            "SamplingImportance",
            "1.000000e+00",
            " The sampling weights of events in epochs which successful (worse estimator "
            "than before) are multiplied with SamplingImportance, else they are divided.",
        ),
        ("SamplingTraining", "True", "The training sample is sampled"),
        ("SamplingTesting", "False", "The testing sample is sampled"),
        ("ResetStep", "50", "How often BFGS should reset history"),
        ("Tau", "3.000000e+00", 'LineSearch "size step"'),
        ("BPMode", "sequential", "Back-propagation learning mode: sequential or batch"),
        (
            "BatchSize",
            "-1",
            "Batch size: number of events/batch, only set if in Batch Mode, -1 for "
            "BatchSize=number_of_events",
        ),
        (
            "ConvergenceImprove",
            "1.000000e-30",
            "Minimum improvement which counts as improvement (<0 means automatic "
            "convergence check is turned off)",
        ),
        (
            "ConvergenceTests",
            "-1",
            "Number of steps (without improvement) required for convergence (<0 means "
            "automatic convergence check is turned off)",
        ),
        ("UseRegulator", "False", "Use regulator to avoid over-training"),
        ("UpdateLimit", "10000", "Maximum times of regulator update"),
        (
            "CalculateErrors",
            "False",
            "Calculates inverse Hessian matrix at the end of the training to be able to "
            "calculate the uncertainties of an MVA value",
        ),
        (
            "WeightRange",
            "1.000000e+00",
            "Take the events for the estimator calculations from small deviations from the "
            "desired value to large deviations only over the weight range",
        ),
    ),
    "PDEFoam": (
        ("SigBgSeparate", "False", "Separate foams for signal and background"),
        (
            "TailCut",
            None,
            "Fraction of outlier events that are excluded from the foam in each dimension",
        ),
        (
            "VolFrac",
            None,
            "Size of sampling box, used for density calculation during foam build-up "
            "(maximum value: 1.0 is equivalent to volume of entire foam)",
        ),
        ("nActiveCells", None, "Maximum number of active cells to be created by the foam"),
        ("nSampl", None, "Number of generated MC events per cell"),
        ("nBin", None, "Number of bins in edge histograms"),
        ("Compress", None, "Compress foam output file"),
        ("MultiTargetRegression", "False", "Do regression with multiple targets"),
        ("Nmin", None, "Number of events in cell required to split cell"),
        ("MaxDepth", "0", "Maximum depth of cell tree (0=unlimited)"),
        ("FillFoamWithOrigWeights", "False", "Fill foam with original or boost weights"),
        ("UseYesNoCell", "False", "Return -1 or 1 for bkg or signal like events"),
        ("DTLogic", "None", "Use decision tree algorithm to split cells"),
        ("Kernel", None, "Kernel type used"),
        ("TargetSelection", "Mean", "Target selection method"),
    ),
    "PDERS": (
        ("VolumeRangeMode", None, "Method to determine volume size"),
        ("KernelEstimator", None, "Kernel estimation function"),
        ("DeltaFrac", "3.000000e+00", "nEventsMin/Max for minmax and rms volume range"),
        ("NEventsMin", None, "nEventsMin for adaptive volume range"),
        ("NEventsMax", None, "nEventsMax for adaptive volume range"),
        ("MaxVIterations", "1.500000e+02", "MaxVIterations for adaptive volume range"),
        ("InitialScale", "9.900000e-01", "InitialScale for adaptive volume range"),
        ("GaussSigma", None, "Width (wrt volume size) of Gaussian kernel estimator"),
        ("NormTree", None, "Normalize binary search tree"),
    ),
    "RuleFit": (
        ("GDTau", None, "Gradient-directed (GD) path: default fit cut-off"),
        ("GDTauPrec", None, "GD path: precision of tau"),
        ("GDStep", None, "GD path: step size"),
        ("GDNSteps", None, "GD path: number of steps"),
        ("GDErrScale", None, "Stop scan when error > scale*errmin"),
        ("LinQuantile", "2.500000e-02", "Quantile of linear terms (removes outliers)"),
        ("GDPathEveFrac", "5.000000e-01", "Fraction of events used for the path search"),
        ("GDValidEveFrac", "5.000000e-01", "Fraction of events used for the validation"),
        ("fEventsMin", None, "Minimum fraction of events in a splittable node"),
        ("fEventsMax", None, "Maximum fraction of events in a splittable node"),
        ("nTrees", None, "Number of trees in forest."),
        (
            "ForestType",
            "adaboost",
            "Method to use for forest generation (AdaBoost or RandomForest)",
        ),
        ("RuleMinDist", None, "Minimum distance between rules"),
        ("MinImp", None, "Minimum rule importance accepted"),
        ("Model", None, "Model to be used"),
        ("RuleFitModule", None, "Which RuleFit module to use"),
        ("RFWorkDir", "./rulefit", "Friedman's RuleFit module (RFF): working dir"),
        ("RFNrules", "2000", "RFF: Mximum number of rules"),
        ("RFNendnodes", "4", "RFF: Average number of end nodes"),
    ),
    "SVM": (
        ("Kernel", "RBF", "Pick which kernel ( RBF or MultiGauss )"),
        ("Gamma", None, "RBF kernel parameter: Gamma (size of the Kernel)"),
        ("Order", "3", "Polynomial Kernel parameter: polynomial order"),
        ("Theta", "1.000000e+00", "Polynomial Kernel parameter: polynomial theta"),
        ("GammaList", "", "MultiGauss parameters"),
        ("Tune", "All", "Tune Parameters"),
        ("KernelList", "None", "Sum or product of kernels"),
        ("Loss", "hinge", "Loss function"),
        ("C", "1.000000e+00", "Cost parameter"),
        ("Tol", None, "Tolerance parameter"),
        ("MaxIter", "1000", "Maximum number of training loops"),
    ),
}


def declared(type_name: str) -> tuple[Declared, ...]:
    """The options of a method of type ``type_name``, in the order TMVA declares them."""
    own = OWN.get(type_name, ())
    ahead = AHEAD.get(type_name, 0)
    return (*own[:ahead], *BASE, *own[ahead:])


def typed(text: str) -> Any:
    """A default as the type of the option it is the default of, told from how it is written."""
    if text in ("True", "False"):
        return text == "True"
    if re.fullmatch(r"-?\d+", text):
        return int(text)
    return float(text) if re.fullmatch(r"-?\d\.\d+e[+-]\d+", text) else text
