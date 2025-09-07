package smartgrid_api;

import weka.core.Instances;
import weka.core.converters.ConverterUtils.DataSource;
import weka.core.converters.ArffSaver;
import weka.core.converters.CSVSaver;

import java.io.File;
import weka.filters.Filter;
import weka.filters.unsupervised.attribute.StringToNominal;

public class SmartGrid_API {

    public static void main(String[] args) {
        try {

            DataSource source = new DataSource(
                    "C:\\Users\\USER\\OneDrive\\Documents\\NetBeansProjects\\SmartGrid_API\\smart_grid.arff"
            );
            Instances data = source.getDataSet();
            if (data.classIndex() < 0 && data.numAttributes() > 0) {
                data.setClassIndex(data.numAttributes() - 1);
            }
            System.out.println("Loaded " + data.numInstances() + " instances.");

            // 2) Preprocessing
            Preprocessor pre = new Preprocessor();

            Instances noMissing = pre.handleMissingValues(data);
            Instances deduped = pre.removeDuplicateRows(noMissing);

            // Add is_holiday after "Holiday name"
            final String HOL_ATTR = "Holiday name";
            Instances withHoliday = pre.addIsHolidayBinary(deduped, HOL_ATTR);

            // Add month/year after "Date"
            final String DATE_ATTR = "Date";
            Instances withDateFeatures = pre.addMonthYearFromDateString(withHoliday, DATE_ATTR);

            // 3) Convert string attributes to nominal (required for SMOreg)
            StringToNominal stn = new StringToNominal();
            stn.setAttributeRange("first-last"); 
            stn.setInputFormat(withDateFeatures);
            Instances finalData = Filter.useFilter(withDateFeatures, stn);

            // 4) Save processed dataset
            ArffSaver arffSaver = new ArffSaver();
            arffSaver.setInstances(finalData);
            arffSaver.setFile(new File("smart_grid_final.arff"));
            arffSaver.writeBatch();

            CSVSaver csvSaver = new CSVSaver();
            csvSaver.setInstances(finalData);
            csvSaver.setFile(new File("smart_grid_final.csv"));
            csvSaver.writeBatch();

            System.out.println("Saved: smart_grid_final.{arff,csv}");

            // 5) Train SMOreg model
            String targetAttr = "Highest Generation (Generation end)";
            SMORegressionModel regModel = new SMORegressionModel();

            regModel.train(finalData, targetAttr);
            regModel.evaluate(finalData, targetAttr);

            // 6) Predict first instance
            double prediction = regModel.predict(finalData.instance(0));
            System.out.println("Predicted value for first instance: " + prediction);

            String target = "Highest Generation (Generation end)";
            String[] features = {
                "month",
                "year",
                "Day of the week",
                "Maximum Temperature in Dhaka was",
                "Gas/LF limitation",
                "Coal supply Limitation",
                "Low water level in Kaptai lake",
                "Plants under shut down/ maintenance",
                "is_holiday"
            };

        } catch (Exception e) {
            e.printStackTrace();
        }
    }
}




