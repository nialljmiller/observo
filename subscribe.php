<?php
// Log server-side failures without exposing filesystem paths to visitors.
error_reporting(E_ALL);
ini_set('display_errors', 0);
ini_set('log_errors', 1);

// Initialize message variable
$message = '';
$success = false;

// Process form submission
if ($_SERVER["REQUEST_METHOD"] == "POST" && is_string($_POST['email'] ?? null)) {
    $email = strtolower(trim($_POST['email']));
    
    if (!filter_var($email, FILTER_VALIDATE_EMAIL)) {
        $message = "That is not a valid email address.";
    } else {
        // Store in the specified directory
        $subscribers_file = '/media/data4/JBOD_remainder/.weather_station_private/subscribers.txt';
        $max_subscribers = 100;  // limits mail sent from the station's account if the form is abused
        $handle = @fopen($subscribers_file, 'c+');

        if ($handle && flock($handle, LOCK_EX)) {
            rewind($handle);
            $contents = stream_get_contents($handle);
            $current_emails = array_values(array_filter(array_map(
                fn($value) => strtolower(trim($value)),
                preg_split('/\R/', $contents ?: '')
            )));

            // The same reply for new and existing addresses, so that the form does
            // not reveal who is subscribed.
            $done = "Subscribed. You will receive the daily weather summary by email.";
            if (in_array($email, $current_emails, true)) {
                $message = $done;
                $success = true;
            } elseif (count($current_emails) >= $max_subscribers) {
                $message = "Subscriptions are closed at the moment.";
            } else {
                fseek($handle, 0, SEEK_END);
                $separator = ($contents === '' || str_ends_with($contents, "\n")) ? '' : PHP_EOL;
                $written = fwrite($handle, $separator . $email . PHP_EOL);
                fflush($handle);
                if ($written !== false) {
                    $message = $done;
                    $success = true;
                }
            }
            flock($handle, LOCK_UN);
            fclose($handle);
        } elseif ($handle) {
            fclose($handle);
        }

        if (!$success && !$message) {
            error_log('Weather subscription could not update the private subscriber file.');
            $message = "Could not save your subscription. Please try again later.";
        }
    }
}
?>
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>Subscribe to the Daily Weather Summary</title>
    <style>
        body {
            font-family: Arial, sans-serif;
            max-width: 600px;
            margin: 0 auto;
            padding: 20px;
        }
        .form-container {
            background: #f8f8f8;
            border: 1px solid #ddd;
            padding: 20px;
            border-radius: 5px;
            box-shadow: 0 2px 5px rgba(0,0,0,0.1);
        }
        .success { 
            color: green;
            padding: 10px;
            background-color: #e7f7e7;
            border-radius: 4px;
        }
        .error { 
            color: #d32f2f;
            padding: 10px;
            background-color: #ffebee;
            border-radius: 4px;
        }
        input[type="email"] {
            width: 100%;
            padding: 10px;
            margin: 10px 0;
            border: 1px solid #ddd;
            border-radius: 4px;
            box-sizing: border-box;
        }
        button {
            background: #4CAF50;
            color: white;
            padding: 10px 15px;
            border: none;
            border-radius: 4px;
            cursor: pointer;
            font-weight: bold;
        }
        button:hover {
            background: #45a049;
        }
        h2 {
            color: #333;
            border-bottom: 1px solid #ddd;
            padding-bottom: 10px;
        }
    </style>
</head>
<body>
    <div class="form-container">
        <h2>Subscribe to the Daily Weather Summary</h2>
        
        <?php if (!empty($message)): ?>
            <p class="<?php echo $success ? 'success' : 'error'; ?>">
                <?php echo htmlspecialchars($message); ?>
            </p>
        <?php endif; ?>
        
        <form method="post">
            <label for="email">Enter your email address:</label>
            <input type="email" id="email" name="email" required 
                   placeholder="youremail@example.com">
            <button type="submit">Subscribe</button>
        </form>
    </div>
</body>
</html>
