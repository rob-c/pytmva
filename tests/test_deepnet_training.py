"""What a deep network says and keeps: its description, its phases, its file, its refusals."""

from __future__ import annotations

import numpy as np
import pytest

from pytmva import DataLoader, Factory, TMVAError, Types
from pytmva.deepnet import DeepNetwork, Training, build, describe_phase, input_shape
from pytmva.deepnet.descent import Phase, loss, read_phases
from pytmva.deepnet.layout import width_of
from pytmva.hooks import TRandom3
from pytmva.log import CONFIG
from trees import ArrayTree, Folder, loader, trained, written

#: An image of three rows of one value, through every kind of layer an image has.
IMAGES = "CONV|2|3|1|1|1|1|0|TANH,BNORM,MAXPOOL|2|1|1|1,RESHAPE|FLAT,LINEAR"
#: Each kind of recurrent layer, giving its states to the next one.
SEQUENCES = "RNN|2|1|3|1|1,LSTM|3|2|3|0|1,GRU|2|3|3|0|1|1,RESHAPE|FLAT,LINEAR"


@pytest.fixture(autouse=True)
def _here(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


def options(layout: str, shape: str, strategy: str = "MaxEpochs=2,LearningRate=1e-2") -> str:
    return (
        f"RandomSeed=3:ValidationSize=40:InputLayout={shape}:Layout={layout}:"
        f"TrainingStrategy=BatchSize=20,TestRepetitions=1,{strategy}"
    )


def spoken(layout: str, shape: str, strategy: str = "MaxEpochs=2") -> None:
    """The network trained by a Factory that says what it does."""
    factory = Factory("job", None, "!V:!Silent:!Color:AnalysisType=Classification")
    factory.BookMethod(loader(), Types.kDL, "M", options(layout, shape, strategy))
    factory.TrainAllMethods()


@pytest.mark.parametrize(("layout", "shape"), [(IMAGES, "1|3|1"), (SEQUENCES, "3|1")])
def test_a_network_read_from_its_file_answers_as_the_one_written(layout, shape):
    from pytmva import Reader

    method = trained(Types.kDL, options(layout, shape))
    cells = {name: np.array([value], "f") for name, value in (("x", 0.3), ("y", -1), ("z", 2))}
    reader = Reader("Silent:!Color")
    for name, cell in cells.items():
        reader.AddVariable(name, cell)
    reader.BookMVA("M", "ds/weights/job_M.weights.xml")
    direct = method.evaluate(np.array([[0.3, -1.0, 2.0]]))[0]
    assert reader.EvaluateMVA("M") == pytest.approx(direct, rel=1e-6)


def test_a_networks_layers_are_described_as_tmva_prints_them(capsys, monkeypatch):
    monkeypatch.setattr(CONFIG, "threads", lambda: 4)
    spoken(IMAGES, "1|3|1")
    shown = capsys.readouterr().out
    assert "Depth = 5  Input = ( 1, 3, 1 )  Batch size = 20  Loss function = C\n" in shown
    assert "training on CPU using MT,  nthreads = 4\n" in shown
    assert "\tLayer 0\t CONV LAYER: \t( W = 1 ,  H = 3 ,  D = 2 ) \t Filter" in shown
    assert "Input/Output = ( 2 , 3 , 20 ) \t Norm dim =     2\t axis = 1\n\n" in shown
    assert "\tLayer 2\t POOL Layer: \t( W = 1 ,  H = 2 ,  D = 2 ) \t Filter" in shown
    assert "Training phase 1 of 1:  Optimizer ADAM (beta1=0.9,beta2=0.999,eps=1e-07)" in shown


def test_a_first_layer_that_normalises_has_a_feature_for_each_variable():
    (layer,) = build("BNORM", (1, 1, 3), 3, 1)
    assert layer.tensor(20) == (3, 1, 20) and not layer.mixes
    assert " Norm dim =     3\t axis = -1" in layer.describe(20)


def test_a_later_phase_with_batches_of_another_size_ends_the_training(capsys):
    strategy = "MaxEpochs=1|BatchSize=10,TestRepetitions=1,MaxEpochs=1"
    trained(Types.kDL, options("DENSE|4|TANH,BNORM,LINEAR", "3", strategy))
    trained(Types.kDL, options(IMAGES, "1|3|1", strategy))
    said = capsys.readouterr().err
    for side in ("height", "depth"):
        assert (
            f"Error in <TMVA::MethodDL::Train>: Given batch {side} of 20 (specified in BatchLayout)"
            "  should be equal to given batch size 10\n"
        ) in said


@pytest.mark.parametrize(
    ("layout", "shape", "strategy", "why"),
    [
        ("LSTM|4|2|3|0|1,LINEAR", "3|1", "MaxEpochs=1", "Inconsistent input size"),
        ("LSTM|4|1|2|0|1,LINEAR", "3|1", "MaxEpochs=1", "Inconsistent time steps"),
        ("BNORM,LINEAR", "2|4", "MaxEpochs=1", "2 x 1 x 4 does not hold the 3 input variables"),
        ("CONV|2|2|1|2|1|0|0,LINEAR", "1|3|1", "MaxEpochs=1", r"for layer - .* 3, 2, 0, 2$"),
        ("CONV|2|3|3,LINEAR", "1|3|1", "MaxEpochs=1", r"padding, stride\) 3, 3, 0, 0$"),
        ("CONV|2|3|3,LINEAR", "0|0|0", "MaxEpochs=1", r"padding, stride\) 1, 3, 0, 0$"),
        ("BNORM,RESHAPE|1|2|2,LINEAR", "3", "MaxEpochs=1", "1 x 1 x 3 --> 1 x 2 x 2"),
        ("BNORM,DENSE|2.5,LINEAR", "3", "MaxEpochs=1", "'2.5' is not arithmetic in N"),
        ("BNORM,LINEAR", "3", "BatchSize=300", "smaller than the batch size of 300"),
    ],
)
def test_a_network_that_cannot_be_made_is_refused_with_its_reason(layout, shape, strategy, why):
    with pytest.raises(TMVAError, match=why):
        trained(Types.kDL, options(layout, shape, strategy))


def test_a_deep_network_without_a_training_phase_is_refused():
    with pytest.raises(TMVAError, match="needs one training phase at the least"):
        trained(Types.kDL, "InputLayout=3:Layout=BNORM,LINEAR:TrainingStrategy=")


def test_a_network_of_dense_layers_shows_its_variables_once_they_are_transformed(capsys):
    factory = Factory("job", None, "!V:!Silent:!Color:AnalysisType=Classification")
    booked = options("DENSE|4|TANH,LINEAR", "3") + ":VarTransform=N"
    method = factory.BookMethod(loader(), Types.kDL, "M", booked)
    factory.TrainAllMethods()
    assert "TFHandler_M" in capsys.readouterr().out and len(method.deep.network.layers) == 2


def test_the_shape_of_the_input_is_read_from_as_many_numbers_as_there_are():
    assert input_shape("0|0|0", 5) == (1, 1, 5) and input_shape("7", 5) == (1, 1, 7)
    assert input_shape("10|30", 300) == (10, 1, 30)
    assert input_shape("1|16|16", 256) == (1, 16, 16) and input_shape("x", 4) == (1, 1, 4)


def test_a_width_is_worked_out_from_the_number_of_variables():
    assert [width_of(text, 4) for text in ("128", "N+10", "(n+2)*2", "N/3", "N//2-1")] == [
        128, 14, 12, 1, 1,
    ]  # fmt: skip


def test_a_dense_layers_words_are_read_in_any_order_and_the_rest_left_out():
    dense, last = build("DENSE|RELU|8|9, ,|,LINEAR|0", (1, 1, 3), 3, 2)
    assert (dense.function, dense.shape) == ("relu", (1, 1, 8))
    assert (last.function, last.shape) == ("linear", (1, 1, 2))
    (conv,) = build("CONV|2|1|1|1|1|0|0", (1, 2, 2), 4, 1)
    assert conv.function == "tanh"


def test_a_phases_settings_are_read_and_an_unknown_optimiser_is_adam():
    first, second = read_phases(
        "LearningRate=1e-3x,MaxEpochs=9,DropConfig=0.1+0.2,Regularization=L1,Optimizer=SGD| |"
        "Optimizer=NADAM,WeightDecay=,word,ADAM_beta1=0.5"
    )
    assert (first.learning_rate, first.max_epochs, first.dropout) == (1e-3, 9, (0.1, 0.2))
    assert first.regularization == "1" and describe_phase(first) == "SGD"
    assert second.optimizer == "ADAM" and second.decay == 0.0 and second.batch_size == 30


def test_a_layer_with_dropout_gives_some_of_its_inputs_as_nothing_and_the_rest_more():
    net = DeepNetwork(build("DENSE|1|LINEAR", (1, 1, 400), 400, 1), (1, 1, 400), "linear")
    net.initialise("IDENTITY", TRandom3(1))
    net.layers[0].weights[0][:] = 1.0
    sample = np.ones((8, 400)), np.zeros((8, 1)), np.ones(8)
    training = Training(net, sample, sample, "mse", Phase(batch_size=8, dropout=(0.25,)))
    assert "Dropout prob. = 0.75" in net.layers[0].describe(8)
    kept = net.forward(np.ones((8, 400), "f"), True)[:, 0]
    assert kept.mean() == pytest.approx(400, rel=0.1) and len(set(kept)) > 1
    assert training.validate() == pytest.approx(400.0**2)


def test_a_training_stops_once_it_has_gone_too_long_without_a_better_network():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(40, 3))
    sample = x, (x[:, :1] > 0).astype(float), np.ones(40)
    net = DeepNetwork(build("DENSE|3|TANH,LINEAR", (1, 1, 3), 3, 1), (1, 1, 3), "sigmoid")
    net.initialise("ZERO", TRandom3(1))
    phase = Phase(1e-3, batch_size=20, convergence_steps=3, max_epochs=50, interval=2)
    told: list[tuple] = []
    Training(net, sample, sample, "ce", phase).run(1, 0.0, lambda *given: told.append(given))
    # Nothing is better than no loss at all, so the first try's becomes the one to beat.
    assert told[0][0] == 2 and not told[0][2] and told[0][3] == 2
    Training(net, sample, sample, "ce", phase).run(1, -1.0, lambda *given: told.append(given))
    assert len(told) > 2


def test_a_network_asked_about_no_events_answers_none():
    net = DeepNetwork(build("LINEAR", (1, 1, 3), 3, 1), (1, 1, 3), "sigmoid")
    assert net(np.zeros((0, 3))).shape == (0, 1)


def test_the_softmax_loss_is_the_mean_of_the_events_own():
    raw, target = np.array([[0.0, 0.0], [0.0, np.log(3)]]), np.eye(2)
    found = loss("softmax", raw, target, np.array([1.0, 2.0]))
    assert found == pytest.approx((np.log(2) - 2 * np.log(0.75)) / 2)


def array_loader(size: int) -> DataLoader:
    """Two samples of one array variable, of ``size`` elements."""
    made = DataLoader("ds")
    made.AddVariablesArray("v", size)
    for seed, add in enumerate((made.AddSignalTree, made.AddBackgroundTree)):
        values = np.random.default_rng(seed).normal(0.1 * seed, 1.0, (60, size))
        add(ArrayTree(f"tree{seed}", {"v": values}))
    made.PrepareTrainingAndTestTree("", "SplitMode=Random:NormMode=NumEvents:!V")
    return made


def test_an_array_of_variables_is_announced_and_written_as_tmva_does(capsys):
    data = array_loader(3)
    factory = Factory("job", None, "!V:!Silent:!Color:AnalysisType=Classification")
    factory.BookMethod(data, Types.kFisher, "M", "!H:!V")
    factory.TrainAllMethods()
    shown = capsys.readouterr().out
    assert shown.count("Using variable v[0] from array expression v of size 3\n") == 2
    assert data.GetDataSetInfo().GetListOfVariables() == ["v[0]", "v[1]", "v[2]"]
    assert (
        '<Variable VarIndex="1" Expression="v" Label="v" Title="[1]" Unit="" Internal="v[1]" '
        'Type="F[]" Min="3.40282347e+38" Max="-3.40282347e+38"/>'
    ) in written("weights.xml")


@pytest.mark.parametrize(("size", "plotted"), [(3, True), (200, False)])
def test_two_hundred_variables_are_too_many_to_plot(capsys, monkeypatch, size, plotted):
    monkeypatch.setattr("pytmva.output.Output.write_tree", lambda *_, **__: None)
    kept: dict = {}
    settings = "!V:!Silent:!Color:Transformations=None:AnalysisType=Classification"
    factory = Factory("job", Folder("out", kept), settings)
    data = array_loader(size)
    factory.BookMethod(data, Types.kBDT, "M", "!H:!V:NTrees=2:MaxDepth=2")
    factory.TrainAllMethods()
    factory.TestAllMethods()
    assert "TFHandler_Factory" not in capsys.readouterr().out
    factory.EvaluateAllMethods()
    assert any(name.endswith("/v[0]__Signal") for name in kept) is plotted
    said = f"The number of variables is {size} , it is larger than 200" in capsys.readouterr().out
    assert said is not plotted


@pytest.mark.parametrize(("size", "held_back"), [("25%", 50), ("0.3", 60), ("40", 40)])
def test_the_events_held_back_are_a_percentage_a_fraction_or_a_number(size, held_back):
    method = trained(
        Types.kDL,
        f"RandomSeed=3:ValidationSize={size}:Layout=TANH|3,LINEAR:TrainingStrategy="
        "BatchSize=10,MaxEpochs=1,TestRepetitions=1",
    )
    assert method._validation_count(200) == held_back


def test_a_network_booked_for_a_gpu_is_trained_on_the_cpu_and_says_so(capsys):
    factory = Factory("job", None, "!V:!Silent:!Color:AnalysisType=Classification")
    booked = "V:Architecture=GPU:" + options("TANH|3,LINEAR", "3")
    factory.BookMethod(loader(), Types.kDL, "M", booked)
    said = capsys.readouterr().out
    assert "CUDA backend not enabled" in said
    assert "Will now use instead the CPU architecture !" in said


@pytest.mark.parametrize(
    ("asked", "said"),
    [
        ("Architecture=GPU", ["CUDA backend not enabled", "instead the CPU architecture !"]),
        ("CUDNN", ["CUDA backend not enabled"]),
        ("OPENCL", ["The OPENCL architecture has not been", "try using the GPU-CUDA", "CUDA back"]),
        ("STANDARD", ["The STANDARD architecture is not", "We will use instead the CPU"]),
        ("CPU", []),
    ],
)
def test_whatever_architecture_is_asked_for_the_network_is_trained_on_the_cpu(
    asked, said, monkeypatch, capsys
):
    monkeypatch.setattr(CONFIG, "silent", False)  # as a silent factory before this leaves it not
    factory = Factory("job", "!V:!Silent:!Color:AnalysisType=Classification")
    method = factory.BookMethod(loader(), Types.kDL, "M", f"V:Layout=LINEAR:{asked}")
    out = capsys.readouterr().out
    assert [line in out for line in said] == [True] * len(said)
    assert out.count("Will now use the CPU architecture with BLAS") == 1
    assert method.opt("Architecture") == "CPU" and method.opt("VerbosityLevel") == "Verbose"
    name = asked.rpartition("=")[2]
    assert f'    Architecture: "{name}" [' in out.partition("- Default:")[2].partition("- Def")[0]
