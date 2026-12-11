import React, { useRef, useState, useEffect, useCallback } from 'react';
import { StyleSheet, SafeAreaView, StatusBar, Platform, BackHandler } from 'react-native';
import { WebView } from 'react-native-webview';
import * as Device from 'expo-device';
import * as Notifications from 'expo-notifications';

const DEFAULT_API_URL = 'https://shopliftguard-backend.onrender.com';
const API_URL = (process.env.EXPO_PUBLIC_API_URL || DEFAULT_API_URL).replace(/\/+$/, '');

Notifications.setNotificationHandler({
  handleNotification: async () => ({
    shouldShowAlert: true,
    shouldPlaySound: true,
    shouldSetBadge: true,
  }),
});

async function registerForPushNotificationsAsync() {
  if (!Device.isDevice) {
    return null;
  }

  if (Platform.OS === 'android') {
    await Notifications.setNotificationChannelAsync('alerts', {
      name: 'Theft Alerts',
      importance: Notifications.AndroidImportance.MAX,
      vibrationPattern: [0, 250, 250, 250],
      lightColor: '#ff2e2e',
    });
  }

  const { status: existingStatus } = await Notifications.getPermissionsAsync();
  let finalStatus = existingStatus;
  if (existingStatus !== 'granted') {
    const { status } = await Notifications.requestPermissionsAsync();
    finalStatus = status;
  }
  if (finalStatus !== 'granted') {
    return null;
  }

  const tokenData = await Notifications.getExpoPushTokenAsync();
  return tokenData?.data || null;
}

export default function App() {
  const webViewRef = useRef(null);
  const [currentUrl, setCurrentUrl] = useState(API_URL);
  const [expoPushToken, setExpoPushToken] = useState(null);
  const [webViewReady, setWebViewReady] = useState(false);

  const navigateToAlert = useCallback((alertId) => {
    if (!alertId) return;
    const encodedId = encodeURIComponent(String(alertId));
    const targetUrl = `${API_URL}/#alert=${encodedId}`;
    setCurrentUrl(targetUrl);

    if (webViewRef.current) {
      webViewRef.current.injectJavaScript(`
        (function() {
          try {
            window.location.hash = '#alert=${encodedId}';
            if (typeof window.handleHashDeepLink === 'function') {
              window.handleHashDeepLink();
            }
          } catch (e) {}
        })();
        true;
      `);
    }
  }, []);

  const syncPushTokenToWebView = useCallback((token) => {
    if (!token || !webViewRef.current) return;
    const payload = JSON.stringify({
      token,
      platform: Platform.OS,
      device_name: Device.deviceName || Device.modelName || '',
    });
    webViewRef.current.injectJavaScript(`
      (function() {
        try {
          if (typeof window.registerMobilePushToken === 'function') {
            window.registerMobilePushToken(${payload});
          } else {
            fetch((window.API_URL || '') + '/api/push-tokens', {
              method: 'POST',
              credentials: 'same-origin',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify(${payload})
            }).catch(function() {});
          }
        } catch (e) {}
      })();
      true;
    `);
  }, []);

  // Register Expo push token and wire notification tap listeners
  useEffect(() => {
    let isMounted = true;

    registerForPushNotificationsAsync()
      .then((token) => {
        if (isMounted && token) {
          setExpoPushToken(token);
        }
      })
      .catch((err) => {
        console.warn('[Push] Registration failed:', err);
      });

    // Handle cold-start notification tap
    Notifications.getLastNotificationResponseAsync()
      .then((response) => {
        const alertId = response?.notification?.request?.content?.data?.alert_id;
        if (isMounted && alertId) {
          navigateToAlert(alertId);
        }
      })
      .catch(() => {});

    // Handle foreground/background notification tap
    const responseSub = Notifications.addNotificationResponseReceivedListener((response) => {
      const alertId = response?.notification?.request?.content?.data?.alert_id;
      if (alertId) {
        navigateToAlert(alertId);
      }
    });

    return () => {
      isMounted = false;
      responseSub.remove();
    };
  }, [navigateToAlert]);

  // Push token into authenticated WebView session once loaded
  useEffect(() => {
    if (expoPushToken && webViewReady) {
      syncPushTokenToWebView(expoPushToken);
    }
  }, [expoPushToken, webViewReady, syncPushTokenToWebView]);

  // Handle Android physical back button
  useEffect(() => {
    const onBackPress = () => {
      if (webViewRef.current) {
        webViewRef.current.goBack();
        return true;
      }
      return false;
    };
    const sub = BackHandler.addEventListener('hardwareBackPress', onBackPress);
    return () => sub.remove();
  }, []);

  const handleLoadEnd = (event) => {
    const loadedUrl = event?.nativeEvent?.url || '';
    if (loadedUrl.startsWith(API_URL) && !loadedUrl.includes('/login')) {
      setWebViewReady(true);
      if (expoPushToken) {
        syncPushTokenToWebView(expoPushToken);
      }
    }
  };

  return (
    <SafeAreaView style={styles.container}>
      <StatusBar barStyle="light-content" backgroundColor="#0a0c10" />
      <WebView
        ref={webViewRef}
        source={{ uri: currentUrl }}
        onLoadEnd={handleLoadEnd}
        style={styles.webview}
        originWhitelist={['*']}
        allowsInlineMediaPlayback={true}
        bounces={false}
        javaScriptEnabled={true}
        domStorageEnabled={true}
        sharedCookiesEnabled={true}
        thirdPartyCookiesEnabled={true}
      />
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  container: {
    flex: 1,
    backgroundColor: '#0a0c10',
    paddingTop: Platform.OS === 'android' ? StatusBar.currentHeight : 0,
  },
  webview: {
    flex: 1,
    backgroundColor: '#0a0c10',
  },
});
