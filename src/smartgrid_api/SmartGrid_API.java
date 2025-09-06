package smartgrid_api;

import weka.core.Instances;
import weka.core.converters.ConverterUtils.DataSource;
import weka.core.converters.ArffSaver;
import weka.core.converters.CSVSaver;

import java.io.File;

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

            Preprocessor pre = new Preprocessor();

            // 1) Missing values
            Instances noMissing = pre.handleMissingValues(data);

            // 2) Remove duplicates
            Instances deduped = pre.removeDuplicateRows(noMissing);

            // 3) Make "is_holiday" (numeric 0/1) right AFTER "Holiday name"
            final String HOL_ATTR  = "Holiday name";   // <-- exact name
            Instances withHoliday = pre.addIsHolidayBinary(deduped, HOL_ATTR);

            // 4) Add month/year right AFTER "Date"
            final String DATE_ATTR = "Date";           // <-- exact name
            Instances withDateFeatures = pre.addMonthYearFromDateString(withHoliday, DATE_ATTR);

            // 5) Save
            ArffSaver arffSaver = new ArffSaver();
            arffSaver.setInstances(withDateFeatures);
            arffSaver.setFile(new File("smart_grid_final.arff"));
            arffSaver.writeBatch();

            CSVSaver csvSaver = new CSVSaver();
            csvSaver.setInstances(withDateFeatures);
            csvSaver.setFile(new File("smart_grid_final.csv"));
            csvSaver.writeBatch();

            System.out.println("Saved: smart_grid_final.{arff,csv}");
        } catch (Exception e) {
            e.printStackTrace();
        }
    }
}
