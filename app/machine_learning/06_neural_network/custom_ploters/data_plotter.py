import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.dates import DateFormatter, HourLocator
from ual.data_processor import DataProcessor


def plot(
    data_processor: DataProcessor,
    threshold: float | None = None
) -> plt.Figure:
    """Plot input and target values above or equal to the threshold."""

    inputs: pd.DataFrame = data_processor.get_inputs()
    targets: pd.DataFrame = data_processor.get_targets()

    end_time = inputs.index.union(targets.index).max()

    if pd.notna(end_time):
        start_time = end_time - pd.Timedelta(weeks=1)
        inputs = inputs.loc[inputs.index >= start_time]
        targets = targets.loc[targets.index >= start_time]

    # Apply threshold
    if threshold is not None:
        inputs = inputs.where(inputs >= threshold)
        targets = targets.where(targets >= threshold)

    figure, axis = plt.subplots(
        figsize=(22, 6),
        layout="constrained"
    )

    # Plot inputs
    for name, values in inputs.items():
        axis.plot(
            values.index,
            values,
            label=name
        )

    # Plot targets
    for name, values in targets.items():
        axis.plot(
            values.index,
            values,
            color="orange",
            linestyle="--",
            label=name
        )

    axis.set(xlabel="Zeit", ylabel="Wert")

    if pd.notna(end_time):
        axis.set_xlim(start_time, end_time)

        axis.xaxis.set_major_locator(
            HourLocator(
                byhour=range(0, 24, 2),
                tz=end_time.tz
            )
        )

        axis.xaxis.set_major_formatter(
            DateFormatter(
                "%d.%m. %H:%M",
                tz=end_time.tz
            )
        )

    axis.grid(alpha=0.25)
    axis.legend(loc="upper left")
    axis.tick_params(axis="x", labelrotation=90, labelsize=8)

    return figure