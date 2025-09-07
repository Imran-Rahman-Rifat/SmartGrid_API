package smartgrid_api;

import weka.core.Attribute;
import weka.core.Instance;
import weka.core.Instances;
import weka.filters.Filter;
import weka.filters.unsupervised.attribute.ReplaceMissingValues;
import weka.filters.unsupervised.instance.RemoveDuplicates;

import java.time.LocalDateTime;
import java.time.format.DateTimeFormatter;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.Locale;
import weka.filters.unsupervised.attribute.StringToNominal;

/**
 * Preprocessing helpers:
 *  1) handleMissingValues
 *  2) removeDuplicateRows
 *  3) addIsHolidayBinary (from "Holiday name" STRING -> numeric 0/1) inserted right after that column
 *  4) addMonthYearFromDateString (insert month/year after Date column)
 */
public class Preprocessor {

    // Expected date-time format: e.g., "2019-11-21 00:00:00"
    private static final DateTimeFormatter FMT =
            DateTimeFormatter.ofPattern("yyyy-MM-dd HH:mm:ss");

    /** Replace missing values (numeric -> mean, nominal -> mode, etc.). */
    public Instances handleMissingValues(Instances data) throws Exception {
        if (data == null) throw new IllegalArgumentException("data is null");
        String className = data.classIndex() >= 0 ? data.classAttribute().name() : null;

        ReplaceMissingValues rmv = new ReplaceMissingValues();
        rmv.setInputFormat(data);
        Instances out = Filter.useFilter(data, rmv);

        if (className != null) out.setClassIndex(out.attribute(className).index());
        return out;
    }

    /** Remove exact duplicate rows. */
    public Instances removeDuplicateRows(Instances data) throws Exception {
        if (data == null) throw new IllegalArgumentException("data is null");
        String className = data.classIndex() >= 0 ? data.classAttribute().name() : null;

        RemoveDuplicates dup = new RemoveDuplicates();
        dup.setInputFormat(data);
        Instances out = Filter.useFilter(data, dup);

        if (className != null) out.setClassIndex(out.attribute(className).index());
        return out;
    }

    /**
     * NEW: Create numeric binary "is_holiday" right after the given holiday-name column.
     * Rule: if value == "No Holiday" (case-insensitive; quotes/spaces stripped) -> 0, else -> 1.
     * Missing/empty -> 0.
     */
    public Instances addIsHolidayBinary(Instances data, String holidayAttrName) throws Exception {
        if (data == null) throw new IllegalArgumentException("data is null");
        if (holidayAttrName == null || holidayAttrName.isEmpty())
            throw new IllegalArgumentException("holidayAttrName must be provided");

        Attribute holAttr = data.attribute(holidayAttrName);
        if (holAttr == null)
            throw new IllegalArgumentException("Holiday attribute '" + holidayAttrName + "' not found.");

        // Work on a copy
        Instances out = new Instances(data);
        String classAttrName = (out.classIndex() >= 0) ? out.classAttribute().name() : null;

        // Insert numeric is_holiday AFTER the holiday-name column
        int holIdx = out.attribute(holidayAttrName).index();
        String newName = "is_holiday";
        if (out.attribute(newName) != null) {
            // avoid name clash
            int k = 2;
            while (out.attribute(newName + "_" + k) != null) k++;
            newName = newName + "_" + k;
        }
        Attribute isHolAttr = new Attribute(newName); // numeric 0/1
        out.insertAttributeAt(isHolAttr, holIdx + 1);
        int isHolIdx = out.attribute(newName).index();

        // Populate 0/1
        for (int i = 0; i < out.numInstances(); i++) {
            Instance inst = out.instance(i);

            double val = 0.0; // default to 0
            if (!inst.isMissing(holIdx)) {
                try {
                    String raw = inst.stringValue(holIdx);
                    if (raw != null) raw = raw.trim();
                    // Strip surrounding quotes if present
                    if (raw != null && raw.length() >= 2) {
                        char f = raw.charAt(0), l = raw.charAt(raw.length() - 1);
                        if ((f == '"' && l == '"') || (f == '\'' && l == '\'')) {
                            raw = raw.substring(1, raw.length() - 1);
                        }
                    }
                    if (raw != null && !raw.isEmpty()) {
                        if (!raw.equalsIgnoreCase("No Holiday")) {
                            val = 1.0; // anything other than "No Holiday" counts as holiday
                        }
                    }
                } catch (Exception ignore) {
                    // if it's not string (unexpected), keep default 0
                }
            }
            inst.setValue(isHolIdx, val);
        }

        if (classAttrName != null) out.setClassIndex(out.attribute(classAttrName).index());
        return out;
    }
    
     
    
    /** From STRING date ("yyyy-MM-dd HH:mm:ss"), insert numeric month/year immediately AFTER Date column. */
    public Instances addMonthYearFromDateString(Instances data, String dateAttrName) throws Exception {
        if (data == null) throw new IllegalArgumentException("data is null");
        if (dateAttrName == null || dateAttrName.isEmpty())
            throw new IllegalArgumentException("dateAttrName must be provided");

        Attribute dateAttr = data.attribute(dateAttrName);
        if (dateAttr == null)
            throw new IllegalArgumentException("Date attribute '" + dateAttrName + "' not found.");

        Instances out = new Instances(data);
        String classAttrName = (out.classIndex() >= 0) ? out.classAttribute().name() : null;

        int dateIdx = out.attribute(dateAttrName).index();

        Attribute monthAttr = new Attribute("month");
        Attribute yearAttr  = new Attribute("year");
        out.insertAttributeAt(monthAttr, dateIdx + 1);
        int monthIdx = out.attribute("month").index();
        out.insertAttributeAt(yearAttr, monthIdx + 1);

        dateIdx  = out.attribute(dateAttrName).index();
        monthIdx = out.attribute("month").index();
        int yearIdx = out.attribute("year").index();

        for (int i = 0; i < out.numInstances(); i++) {
            Instance inst = out.instance(i);
            if (inst.isMissing(dateIdx)) { inst.setMissing(monthIdx); inst.setMissing(yearIdx); continue; }
            try {
                String raw = inst.stringValue(dateIdx).trim();
                if (raw.length() >= 2) {
                    char f = raw.charAt(0), l = raw.charAt(raw.length()-1);
                    if ((f=='"' && l=='"') || (f=='\'' && l=='\'')) raw = raw.substring(1, raw.length()-1);
                }
                LocalDateTime dt = LocalDateTime.parse(raw, FMT);
                inst.setValue(monthIdx, dt.getMonthValue());
                inst.setValue(yearIdx, dt.getYear());
            } catch (Exception e) {
                inst.setMissing(monthIdx);
                inst.setMissing(yearIdx);
            }
        }

        if (classAttrName != null) out.setClassIndex(out.attribute(classAttrName).index());
        return out;
    }
}
