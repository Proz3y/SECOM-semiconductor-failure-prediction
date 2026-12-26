// @ts-nocheck

import { useState } from "react";
import results from "./results.json";

const dataset = {
  total_observations: results.dataset.total_observations,
  sensor_features: results.dataset.total_sensor_features,
  passes: results.dataset.total_passes,
  failures: results.dataset.total_failures,
  failure_rate: results.dataset.total_failure_rate,
};

const evaluation = {
  accuracy: results.metrics.accuracy,
  precision_failure: results.metrics.precision,
  recall_failure: results.metrics.recall,
  f1_failure: (2 * results.metrics.precision *  results.metrics.recall) / (results.metrics.precision +  results.metrics.recall),
  average_gap: results.metrics.average_gap,
  log10_likelihood: results.metrics.log10_likelihood,
  mean_log10_likelihood: results.metrics.mean_log10_likelihood,
  recall_95_percent_interval: results.metrics.recall_95_percent_interval,
};

const matrix = results.confusion_matrix;
const calibrationData = [
  { group: "0.0-0.1", observations: 244, predicted: 0.009938, actual: 0.053279},
  { group: "0.1-0.2", observations: 12, predicted: 0.136664, actual: 0.166667},
  { group: "0.2-0.3", observations: 4, predicted: 0.244297, actual: 0},
  { group: "0.3-0.4", observations: 6, predicted: 0.354824, actual: 0},
  { group: "0.4-0.5", observations: 9, predicted: 0.451347, actual: 0.053279},
  { group: "0.5-0.6", observations: 7, predicted: 0.546522, actual: 0.142857},
  { group: "0.6-0.7", observations: 4, predicted: 0.657099, actual: 0.25},
  { group: "0.7-0.8", observations: 7, predicted: 0.862835, actual: 0.142857},
  { group: "0.8-0.9", observations: 21, predicted: 0.981379, actual: 0.142857},
]

const plum = "#501D29";
const taupe = "#A18A7C";
const cream = "#E9DED0";
const dark = "#292323";
const muted = "#75665F";

function probability(z: number) {
  return 1 / (1 + Math.exp(-z));
}

function percent(value: number) {
  return `${(value * 100).toFixed(2)}%`;
}

function Section({
  number,
  title,
  children
}: {
  number: string;
  title: string;
  children: React.ReactNode;
}) {
  return (
    <section className="section">
      <div className="section-heading">
        <span>{number}</span>
        <h2>{title}</h2>
      </div>
      {children}
    </section>
  );
}

function Metric({
  label,
  value,
  explanation
}: {
  label: string;
  value: string;
  explanation: string;
}) {
  return (
    <div className="metric">
      <p className="metric-label">{label}</p>
      <p className="metric-value">{value}</p>
      <p className="metric-explanation">{explanation}</p>
    </div>
  );
}

function CalibrationChart() {
  const left = 65;
  const top = 25;
  const width = 470;
  const height = 310;
  const x = (value: number) => left + value * width;
  const y = (value: number) => top + (1 - value) * height;

  return (
    <div className="panel" style={{ marginTop: 25 }}>

      <h3>Calibration reliability diagram</h3>

      <p>
        Each point compares the average predicted failure probability
        with the actual failure rate in that probability group. The
        diagonal represents perfect calibration.
      </p>

      <svg 
        viewBox="0 0 580 410"
        role="img"
        aria-label="Calibration chart comparing predicted failure
        probabilities with actual failure rates"
        style={{ width: "100%", height: "auto" }}
      >
        {[0, 0.2, 0.4, 0.6, 0.8, 1].map((value) => (

          <g key={value}>
            <line
              x1={left}
              y1={y(value)}
              x2={left + width}
              y2={y(value)}
              stroke="#D2C4B9"
              strokeWidth="1"
            />

            <text
              x={left - 12}
              y={y(value) + 5}
              textAnchor="end"
              fontSize="13"
              fill={dark}
            >
              {value.toFixed(1)}  
            </text>  

            <text
              x={x(value)}
              y={top + height + 22}
              textAnchor="middle"
              fontSize="13"
              fill={dark}
            >
              {value.toFixed(1)}
            </text>
          </g>
        ))}

        <line
          x1={left}
          y1={top + height}
          x2={left + width}
          y2={top}
          stroke={taupe}
          strokeWidth="2"
          strokeDasharray="7 5"
        />

        {calibrationData.map((point) => (
          <g key={point.group}>
            <circle
              cx={x(point.predicted)}
              cy={y(point.actual)}
              r={Math.max(5, Math.sqrt(point.observations) * 1.5)}
              fill={plum}
              stroke="white"
              strokeWidth="1.5"
            >
              <title>
                {`${point.group}: predicted $ {percent(point.predicted)},
                actual $ {percent(point.actual)}, ${point.observations}
                observations`}
              </title>
            </circle>
          </g>
        ))}

        <line
          x1={left}
          y1={top}
          x2={left}
          y2={top + height}
          stroke={dark}
          strokeWidth="2"
        />

        <line
          x1={left}
          y1={top + height}
          x2={left + width}
          y2={top + height}
          stroke={dark}
          strokeWidth="2"
        />

        <text
          x={left + width / 2}
          y="395"
          textAnchor="middle"
          fontSize="14"
          fill={dark}
        >
          Mean predictedfailure probability
        </text>

        <text
          transform={ `translate(17 ${top + height / 2}) rotate(-90)`}
          textAnchor="middle"
          fontSize="14"
          fill={dark}
        >
          Actual failure rate
        </text>
      </svg>

      <p className="equation-note">
        The dashed diagonal represents perfect calibration.
        Points farther from this line indicate larger differences 
        between predicted probabilities and observed failure
        rates. Point sizes represent the number of observations
        in each group.
      </p>
    </div>
  );
}

function PerformanceChart() {
  const values = [
    { label: "Accuracy", value: evaluation.accuracy },
    { label: "Failure precision", value: evaluation.precision_failure },
    { label: "Failure recall", value: evaluation.recall_failure },
    { label: "Failure F1 score", value: evaluation.f1_failure },
  ];

  return(
    <div className="panel" styl={{ marginTop: 25 }}>

      <h3>Model performance comparison</h3>

      <p>
        The chart compares the four classification metrics.
        All values are displayed on a scale from 0% to 100%.
      </p>

      {values.map((item) => (
        <div className="bar-row" key={item.label}>
          <div className="bar-label">
            <span>{item.label}</span>
            <strong>{percent(item.value)}</strong>
          </div>

          <div
            className="bar-track"
            role="progressbar"
            aria-label={item.label}
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={Number((item.value * 100).toFixed(2))}
          >
            <div
              className="bar-fill"
              style={{ width: percent(item.value) }}
            />
          </div>
        </div>
      ))}
    </div>
  );
}

export default function App() {
  const [z, setZ] = useState(0);

  const predictedProbability = probability(z);
  const metrics = results.metrics;
  const matrix = results.confusion_matrix;

  return (
    <main>
      <style>{`
        * {
          box-sizing: border-box;
        }

        body {
          margin: 0;
          background: ${cream};
          color: ${dark};
          font-family: Arial, sans-serif;
          font-size: 16px;
          line-height: 1.7;
        }

        main {
          width: min(1100px, 92%);
          margin: auto;
        }

        .topbar {
          display: flex;
          justify-content: space-between;
          align-items: center;
          padding: 25px 0;
          border-bottom: 1px solid ${taupe};
          gap: 15px;
        }

        .brand {
          color: ${plum};
          font-family: Georgia, serif;
          font-weight: bold;
          letter-spacing: 1px;
        }

        .topbar span {
          color: ${muted};
          font-size: 14px;
        }

        .hero {
          padding: 85px 0 75px;
          border-bottom: 1px solid ${taupe};
        }

        .eyebrow {
          color: ${taupe};
          font-size: 13px;
          font-weight: bold;
          letter-spacing: 2px;
          text-transform: uppercase;
        }

        h1, h2, h3 {
          font-family: Georgia, serif;
          color: ${plum};
          line-height: 1.2;
        }

        h1 {
          font-size: clamp(38px, 7vw, 68px);
          max-width: 850px;
          margin: 20px 0;
        }

        .hero-description {
          max-width: 720px;
          font-size: 19px;
          color: ${muted};
        }

        .research-question {
          margin-top: 35px;
          padding: 24px;
          background: rgba(255,255,255,0.35);
          border-left: 5px solid ${plum};
          max-width: 800px;
        }

        .research-question strong {
          color: ${plum};
        }

        .section {
          padding: 65px 0;
          border-bottom: 1px solid ${taupe};
        }

        .section-heading {
          display: flex;
          align-items: baseline;
          gap: 18px;
          margin-bottom: 28px;
        }

        .section-heading span {
          color: ${taupe};
          font-weight: bold;
        }

        h2 {
          font-size: 30px;
          margin: 0;
        }

        h3 {
          font-size: 21px;
        }

        .grid {
          display: grid;
          grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
          gap: 15px;
        }

        .metric, .panel {
          background: rgba(255,255,255,0.42);
          border: 1px solid rgba(161,138,124,0.55);
          border-radius: 8px;
          padding: 22px;
        }

        .metric-label {
          color: ${muted};
          margin: 0;
          font-size: 14px;
        }

        .metric-value {
          color: ${plum};
          font-family: Georgia, serif;
          font-size: 31px;
          font-weight: bold;
          margin: 8px 0;
        }

        .metric-explanation {
          color: ${muted};
          font-size: 14px;
          margin: 0;
        }

        .two-column {
          display: grid;
          grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
          gap: 25px;
        }

        .equation {
          padding: 25px;
          background: ${plum};
          color: white;
          border-radius: 8px;
          font-family: Georgia, serif;
          font-size: clamp(18px, 3vw, 26px);
          text-align: center;
          overflow-wrap: anywhere;
        }

        .equation-note {
          color: ${muted};
          font-size: 14px;
        }

        .calculator {
          background: ${plum};
          color: white;
          border-radius: 10px;
          padding: 30px;
        }

        .calculator h3 {
          color: white;
        }

        .calculator label {
          display: block;
          margin: 20px 0 10px;
        }

        input[type="range"] {
          width: 100%;
          accent-color: ${cream};
          cursor: pointer;
        }

        .probability-output {
          font-family: Georgia, serif;
          font-size: 38px;
          margin: 10px 0;
        }

        .probability-track {
          height: 14px;
          width: 100%;
          background: rgba(255,255,255,0.25);
          border-radius: 20px;
          overflow: hidden;
        }

        .probability-fill {
          height: 100%;
          background: ${cream};
          transition: width 0.15s ease;
        }

        .matrix {
          display: grid;
          grid-template-columns: repeat(2, minmax(0, 1fr));
          gap: 10px;
          margin-top: 20px;
        }

        .matrix-cell {
          padding: 22px 10px;
          text-align: center;
          background: rgba(255,255,255,0.45);
          border: 1px solid ${taupe};
          border-radius: 7px;
        }

        .matrix-cell strong {
          display: block;
          color: ${plum};
          font-size: 27px;
        }

        .matrix-cell span {
          font-size: 14px;
          color: ${muted};
        }

        .bar-row {
          margin: 18px 0;
        }

        .bar-label {
          display: flex;
          justify-content: space-between;
          gap: 10px;
          font-size: 14px;
        }

        .bar-track {
          background: rgba(161,138,124,0.25);
          height: 12px;
          border-radius: 10px;
          overflow: hidden;
        }

        .bar-fill {
          height: 100%;
          background: ${plum};
        }

        .warning {
          border-left: 4px solid ${plum};
          background: rgba(255,255,255,0.4);
          padding: 20px;
          margin-top: 25px;
        }

        a {
          color: ${plum};
          overflow-wrap: anywhere;
        }

        footer {
          padding: 35px 0;
          color: ${muted};
          font-size: 14px;
        }

        @media (max-width: 600px) {
          .hero {
            padding: 55px 0;
          }

          .section {
            padding: 45px 0;
          }

          .section-heading {
            gap: 10px;
          }

          h2 {
            font-size: 25px;
          }

          .topbar {
            align-items: flex-start;
            flex-direction: column;
          }
        }
      `}</style>

      <header className="topbar">
        <div className="brand">PROBABILITY & AI</div>
        <span>Final Research Project · 2026</span>
      </header>

      <section className="hero">
        <p className="eyebrow">Statistical modelling · Semiconductor manufacturing</p>

        <h1>Semiconductor Manufacturing Failure Prediction</h1>

        <p className="hero-description">
          An investigation into how logistic regression and probability
          can be used to estimate the likelihood of manufacturing failure
          from sensor measurements.
        </p>

        <div className="research-question">
          <strong>Research question</strong>
          <p>
            How accurately can probability predict whether a semiconductor
            manufacturing observation will result in failure?
          </p>
        </div>
      </section>

      <Section number="01" title="The dataset">
        <p>
          This project uses the SECOM dataset, which contains manufacturing
          observations and sensor measurements collected during a
          semiconductor production process.
        </p>

        <div className="grid">
          <Metric
            label="Total observations"
            value={results.dataset.total_observations.toLocaleString()}
            explanation="Manufacturing observations"
          />
          <Metric
            label="Sensor features"
            value={String(results.dataset.total_sensor_features)}
            explanation="Original measurement variables"
          />
          <Metric
            label="Pass observations"
            value={results.dataset.total_passes.toLocaleString()}
            explanation="Satisfactory outcomes"
          />
          <Metric
            label="Failure observations"
            value={results.dataset.total_failures.toLocaleString()}
            explanation="Unsuccessful outcomes"
          />
        </div>

        <div className="panel" style={{ marginTop: 20 }}>
          <h3>Class distribution</h3>
          <div className="bar-row">
            <div className="bar-label">
              <span>Pass</span>
              <strong>{percent(results.dataset.total_passes / results.dataset.total_observations)}</strong>
            </div>
            <div className="bar-track">
              <div
                className="bar-fill"
                style={{
                  width: percent(results.dataset.total_passes / results.dataset.total_observations)
                }}
              />
            </div>
          </div>

          <div className="bar-row">
            <div className="bar-label">
              <span>Failure</span>
              <strong>{percent(results.dataset.total_failure_rate)}</strong>
            </div>
            <div className="bar-track">
              <div
                className="bar-fill"
                style={{ width: percent(results.dataset.total_failure_rate), background: taupe }}
              />
            </div>
          </div>
        </div>

        <p>
          The dataset is imbalanced: failures represent only about
          6.64% of the observations. This makes it important to examine
          failure recall and precision rather than relying on accuracy alone.
        </p>
      </Section>

      <Section number="02" title="The probability model">
        <p>
          Logistic regression estimates the probability that an observation
          belongs to the failure class. It converts a linear combination
          of sensor measurements into a probability between zero and one.
        </p>

        <div className="equation">
          P(Y = 1 | X) = 1 / (1 + e<sup>−z</sup>)
        </div>

        <p className="equation-note">
          Where z = β₀ + β₁X₁ + β₂X₂ + ... + βₖXₖ.
          The β values are learned model parameters and X values represent
          sensor measurements.
        </p>

        <div className="two-column">
          <div className="panel">
            <h3>Outcome definition</h3>
            <p><strong>Y = 1:</strong> Manufacturing failure</p>
            <p><strong>Y = 0:</strong> Manufacturing pass</p>
          </div>

          <div className="panel">
            <h3>Model configuration</h3>
            <p>Algorithm: Logistic regression</p>
            <p>Class weighting: Balanced</p>
            <p>Regularisation: L2</p>
            <p>Decision threshold: 0.50</p>
          </div>
        </div>
      </Section>

      <Section number="03" title="Interactive probability demonstration">
        <p>
          Change the linear score below to observe how the logistic
          function converts a score into a probability.
        </p>

        <div className="calculator">
          <h3>Logistic function calculator</h3>

          <label htmlFor="score">
            Linear score (z): <strong>{z.toFixed(1)}</strong>
          </label>

          <input
            id="score"
            type="range"
            min="-6"
            max="6"
            step="0.1"
            value={z}
            onChange={(event) => setZ(Number(event.target.value))}
          />

          <p>Estimated probability from the logistic function:</p>

          <div className="probability-output">
            {percent(predictedProbability)}
          </div>

          <div
            className="probability-track"
            role="progressbar"
            aria-label="Demonstration probability"
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={Number((predictedProbability * 100).toFixed(1))}
          >
            <div
              className="probability-fill"
              style={{ width: percent(predictedProbability) }}
            />
          </div>

          <p>
            {predictedProbability >= 0.5
              ? "The demonstration probability is at or above the 0.50 threshold."
              : "The demonstration probability is below the 0.50 threshold."}
          </p>

          <button
            type="button"
            onClick={() => setZ(0)}
            style={{
              padding: "10px 18px",
              borderRadius: 5,
              border: "none",
              background: cream,
              color: plum,
              fontWeight: "bold",
              cursor: "pointer"
            }}
          >
            Reset score
          </button>
        </div>

        <p className="equation-note">
          This is an educational demonstration of the logistic function.
          It is not a live prediction from the trained SECOM model because
          it does not process the original sensor measurements or the
          trained model's preprocessing pipeline.
        </p>
      </Section>

      <Section number="04" title="Experimental design">
        <div className="two-column">
          <div className="panel">
            <h3>Data preparation</h3>
            <p>Missing measurements were handled using median imputation.</p>
            <p>Constant features were removed.</p>
            <p>Measurements were standardised.</p>
          </div>

          <div className="panel">
            <h3>Evaluation design</h3>
            <p>Stratified 80/20 training and test split.</p>
            <p>Random state: 42.</p>
            <p>Class-weighted logistic regression.</p>
            <p>Decision threshold: 0.50.</p>
          </div>
        </div>

        <p>
          Stratification preserves the approximate class proportions
          in the training and test sets. Class weighting was used to
          address the imbalance between pass and failure observations.
        </p>
      </Section>

      <Section number="05" title="Model results">
        <p>
          The following measurements are from the held-out test set.
          The test set contained 314 observations, including 21 failures.
        </p>

        <div className="grid">
          <Metric
            label="Accuracy"
            value={percent(evaluation.accuracy)}
            explanation="Overall proportion classified correctly"
          />
          <Metric
            label="Failure precision"
            value={percent(evaluation.precision_failure)}
            explanation="Proportion of predicted failures that were actual failures"
          />
          <Metric
            label="Failure recall"
            value={percent(evaluation.recall_failure)}
            explanation="Proportion of actual failures detected"
          />
          <Metric
            label="Failure F1 score"
            value={evaluation.f1_failure.toFixed(4)}
            explanation="Harmonic mean of failure precision and recall"
          />
        </div>

        <h3 style={{ marginTop: 35 }}>Confusion matrix</h3>
        <p>
          The matrix compares the model's predicted classifications
          with the actual outcomes.
        </p>

        <div className="panel" style={{ marginTop: 20 }}>
          <p><strong>Actual oucomes compared with predicted outcomes</strong></p>

          <div style={{
            display: "grid",
            gridTemplateComlumns: "1fr 1fr",
            gap: 10,
            textAlign: "center",
            marginBottom: 10
          }}>
            <strong>Predicted pass</strong>
            <strong>Predicted failure</strong>
          </div>

          <div className="matrix">
            <div className="matrix-cell" style={{ background: "#D8C8BC"}}>
              <strong>{matrix.true_negative}</strong>
              <span>True negatives</span>
            </div>

            <div className="matrix-cell" style={{ background: "#E8C9C5" }}>
              <strong>{matrix.false_positive}</strong>
              <span>False positives</span>
            </div>

            <div className="matrix-cell" style={{ background: "#E8C9C5" }}>
              <strong>{matrix.false_negative}</strong>
              <span>False negatives</span>
            </div>

            <div className="matrix-cell" style={{ background: "#D8C8BC" }}>
              <strong>{matrix.true_positive}</strong>
              <span>True positives</span>
            </div>
          </div>

          <p className="equation-note">
            Rows represent actual outcomes. Columns represent predicted outcomes.
          </p>
        </div>

        <PerformanceChart />

        <div className="two-column" style={{ marginTop: 25 }}>
          <Metric
            label="Brier score"
            value={metrics.brier_score.toFixed(4)}
            explanation="Measures probability prediction error; lower is better"
          />
          <CalibrationChart />
          <Metric
            label="Calibration average gap"
            value={metrics.average_gap.toFixed(4)}
            explanation="Average absolute gap across non-empty probability bins; lower is better"
          />
          <Metric
            label="Total log10 likelihood"
            value={metrics.log10_likelihood.toFixed(4)}
            explanation="Logarithmic score; higher is better"
          />
          <Metric
            label="Mean log10 likelihood"
            value={metrics.mean_log10_likelihood.toFixed(6)}
            explanation="Average log10 likelihood per test observation"
          />
        </div>

        <div className="panel" style={{ marginTop: 25 }}>
          <h3>Uncertainty in failure recall</h3>
          <p>
            The 95% Wilson confidence interval for failure recall is
            {` ${percent(metrics.recall_95_percent_interval[0])} to ${percent(metrics.recall_95_percent_interval[1])}.`}
          </p>
        </div>
      </Section>

      <Section number="06" title="Interpretation and limitations">
        <p>
          The model achieved an accuracy of approximately 84.71%.
          However, its failure recall was only 28.57%. It identified
          6 of the 21 failures and missed 15.
        </p>

        <div className="warning">
          <strong>Important finding</strong>
          <p>
            Accuracy alone gives an incomplete picture of performance.
            Because most observations were passes, the model could
            achieve a relatively high accuracy while missing many
            manufacturing failures.
          </p>
        </div>

        <h3>Limitations</h3>
        <ul>
          <li>The dataset contains missing sensor measurements.</li>
          <li>The number of failure observations is relatively small.</li>
          <li>The model has low failure recall on the held-out test set.</li>
          <li>The calibration average gap indicates substantial calibration error.</li>
          <li>Results from one test split may not generalise to other production settings.</li>
          <li>The model identifies statistical associations, not causal relationships.</li>
        </ul>

        <h3>Conclusion</h3>
        <p>
          Logistic regression provides a probability-based approach
          to semiconductor manufacturing failure prediction. However,
          the results show that this model does not detect a sufficiently
          large proportion of failures to be relied upon as a standalone
          failure-detection system. Further investigation and validation
          would be necessary before practical deployment.
        </p>
      </Section>

      <Section number="07" title="Dataset source and disclosure">
        <div className="panel">
          <h3>Dataset</h3>
          <p>SECOM — UCI Machine Learning Repository.</p>
          <p>
            <a
              href="https://archive.ics.uci.edu/dataset/179/secom"
              target="_blank"
              rel="noreferrer"
            >
              View the original dataset
            </a>
          </p>
          <p>
            DOI: 10.24432/C54305
          </p>
        </div>

        <div className="panel" style={{ marginTop: 18 }}>
          <h3>AI-use disclosure</h3>
          <p>
            AI assistance was used during project development for
            explanations, coding guidance, debugging support and
            presentation planning. The modelling decisions, execution
            and interpretation are documented accurately in
            the project's AI notes.
          </p>
        </div>
      </Section>

      <footer>
        <strong>Probability for AI · Final Project</strong>
        <p>Semiconductor Manufacturing Failure Prediction</p>
        <p>Dataset: UCI SECOM</p>
      </footer>
    </main>
  );
}
