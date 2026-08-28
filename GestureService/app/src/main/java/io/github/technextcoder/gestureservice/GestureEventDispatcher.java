package io.github.technextcoder.gestureservice;

import android.content.Context;
import android.content.Intent;

public final class GestureEventDispatcher {
    public static final String ACTION_GESTURE =
            "io.github.technextcoder.gestureservice.GESTURE_EVENT";
    public static final String EXTRA_ACTION = "action";
    public static final String EXTRA_EVENT_TIME = "eventTime";

    public enum Action { PREVIOUS, NEXT }

    private GestureEventDispatcher() {}

    public static void dispatch(Context context, Action action) {
        Intent intent = new Intent(ACTION_GESTURE);
        intent.putExtra(EXTRA_ACTION, action.name());
        intent.putExtra(EXTRA_EVENT_TIME, System.currentTimeMillis());
        context.sendBroadcast(intent);
    }
}
