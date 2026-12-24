# Ideas

Things we have not tried yet. When one is tried, move the result to `progress.md` and remove it here.

## Next
- **Run it on a second camera** with DataFromSky data, to see what holds beyond this one.
- **Treat riders as part of the bicycle or motorcycle** in training, instead of ignoring their separate box. Cheaper alternative: drop a pedestrian box that overlaps a bicycle.

## Training data
- Fill in boxes the teacher misses (mostly close-up trucks and buses) with SAM 2, using the label as the point.
- Fill in missed boxes from the frames before and after in the same track.
- Fewer epochs or frames per run: the first one levelled off after 4 epochs.
- Clean up Light Truck against Heavy Vehicle: some large trucks are labelled Light Truck.
- Add other videos, mainly for rare classes and other camera views.
- Second round: use the fine-tuned model as the new teacher.

## Detector
- Fine-tune YOLOX-x at 640 as the final model instead of YOLOX-m: more accurate before training, and still about 500 fps.
- YOLOX-s, or an input size between 640 and 1280, if we want a different balance of speed and accuracy.
- Fine-tune YOLOX-m at 1280 as an upper limit, to see what 640 costs us.
- Learn from the teacher's confidence scores too, not only its boxes.
- Crop away sky and parking areas so the road gets more pixels at the same speed.
- RF-DETR, if YOLOX stops improving.

## Speed
- Decode video on the GPU, since decoding is now the limit at 640 px.
- Detect on every second or third frame and let the tracker fill the gaps.
- 8-bit (INT8) network.

## Tracking
- Compare colour or appearance when joining pieces, to tell neighbours in a queue apart after a truck or bus hid them.
- OC-SORT or BoT-SORT instead of ByteTrack.
- Learn the typical paths of a camera, and use them to join pieces and estimate hidden positions.
- Smooth positions using past and future frames.
- A better way to recognise new cars on car transporters: the simple rule found too few.
- Leave out areas such as parking lots and petrol stations, chosen per camera.

## Viewer
- Correct mistakes by hand: change a class, remove a vehicle, join two tracks.
- Gates with corners, for roads that a straight line does not fit.
- A printable report, or an Excel file in the layout of the Hungarian count sheets.
- Start the pipeline from the viewer, with a detector that also runs without TensorRT.
- Several recordings of one junction added up into one count.

## Evaluation
- Hand-check a small set of frames to measure real false alarms.
- Test on a camera the model has never seen.
