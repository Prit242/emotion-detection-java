package com.emotion;

import nu.pattern.OpenCV;
import org.opencv.core.*;
import org.opencv.videoio.VideoCapture;
import org.opencv.objdetect.CascadeClassifier;
import org.opencv.imgproc.Imgproc;
import org.opencv.highgui.HighGui;

import java.io.*;
import java.nio.file.Files;
import java.nio.file.StandardCopyOption;

public class Main {

    static {
        OpenCV.loadLocally();
    }

    private static File loadCascade(String name) throws Exception {
        InputStream is = Main.class.getResourceAsStream("/" + name);
        if (is == null) throw new RuntimeException("Missing: " + name);

        File file = File.createTempFile("cascade", ".xml");
        file.deleteOnExit();
        Files.copy(is, file.toPath(), StandardCopyOption.REPLACE_EXISTING);
        return file;
    }

    public static void main(String[] args) throws Exception {

        VideoCapture camera = new VideoCapture(0);
        if (!camera.isOpened()) {
            System.out.println("Camera open nahi hui");
            return;
        }

        CascadeClassifier faceDetector =
                new CascadeClassifier(loadCascade("haarcascade_frontalface_default.xml").getAbsolutePath());

        CascadeClassifier smileDetector =
                new CascadeClassifier(loadCascade("haarcascade_smile.xml").getAbsolutePath());

        Mat frame = new Mat();

        while (true) {

            if (!camera.read(frame)) break;

            Mat gray = new Mat();
            Imgproc.cvtColor(frame, gray, Imgproc.COLOR_BGR2GRAY);
            Imgproc.equalizeHist(gray, gray);

            MatOfRect faces = new MatOfRect();
            faceDetector.detectMultiScale(
                    gray,
                    faces,
                    1.2,
                    5,
                    0,
                    new Size(120, 120),
                    new Size()
            );

            for (Rect face : faces.toArray()) {

                Imgproc.rectangle(frame, face, new Scalar(0, 255, 0), 2);

                Mat faceROI = gray.submat(face);

                // lower half of face = mouth area
                Rect mouthRect = new Rect(
                        0,
                        face.height / 2,
                        face.width,
                        face.height / 2
                );
                Mat mouthROI = faceROI.submat(mouthRect);

                MatOfRect smiles = new MatOfRect();
                smileDetector.detectMultiScale(
                        faceROI,
                        smiles,
                        1.7,
                        22
                );

                String emotion = "NEUTRAL";

                if (smiles.toArray().length > 0) {
                    emotion = "HAPPY";
                } else {
                    // SURPRISE detection using mouth openness
                    Mat thresh = new Mat();
                    Imgproc.threshold(mouthROI, thresh, 120, 255, Imgproc.THRESH_BINARY);

                    double whitePixels = Core.countNonZero(thresh);
                    double totalPixels = thresh.rows() * thresh.cols();

                    double ratio = whitePixels / totalPixels;

                    if (ratio > 0.35) {
                        emotion = "SURPRISE";
                    }
                }

                Imgproc.putText(
                        frame,
                        emotion,
                        new Point(face.x, face.y - 10),
                        Imgproc.FONT_HERSHEY_SIMPLEX,
                        0.9,
                        new Scalar(0, 255, 0),
                        2
                );
            }

            HighGui.imshow("Emotion Detection", frame);

            if (HighGui.waitKey(1) == 'q') break;
        }

        camera.release();
        HighGui.destroyAllWindows();
    }
}
