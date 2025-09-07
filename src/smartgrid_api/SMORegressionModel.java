package smartgrid_api;

import weka.classifiers.functions.SMOreg;
import weka.classifiers.Evaluation;
import weka.core.Instance;
import weka.core.Instances;

import java.util.Random;

public class SMORegressionModel {

    private SMOreg model;

    /** Train SMOreg on the given dataset */
    public void train(Instances data, String targetAttrName) throws Exception {
        if (data == null || data.numInstances() == 0)
            throw new IllegalArgumentException("Data is null or empty");

        // Set class (target) attribute
        if (data.classIndex() < 0) {
            data.setClass(data.attribute(targetAttrName));
        }

        model = new SMOreg();
        model.buildClassifier(data);

        System.out.println("SMOreg regression model trained successfully.");
    }

    /** Evaluate the model on the same dataset */
    public void evaluate(Instances data, String targetAttrName) throws Exception {
        if (model == null) throw new IllegalStateException("Model not trained yet");

        if (data.classIndex() < 0) {
            data.setClass(data.attribute(targetAttrName));
        }

        Evaluation eval = new Evaluation(data);
        eval.evaluateModel(model, data);

        System.out.println("Evaluation summary:");
        System.out.println(eval.toSummaryString());
    }

    /** Predict numeric value for a single instance */
    public double predict(Instance instance) throws Exception {
        if (model == null) throw new IllegalStateException("Model not trained yet");
        return model.classifyInstance(instance);
    }

    /** Get the underlying SMOreg model */
    public SMOreg getModel() {
        return model;
    }
}
